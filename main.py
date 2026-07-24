"""Unitree Go2 in MuJoCo — keyboard-driven trot.

Controls (click the viewer window first so it has focus):
    UP / DOWN    : forward / backward
    LEFT / RIGHT : strafe left / right
    Q / E        : rotate left / right
    J     : jump
    H     : handshake (offer the front-right paw)
    L     : lie down / stand back up (toggle)
    T     : leg stand / drop back to all fours (toggle)
    R     : reset simulation
    SPACE : stop (zero all commands)

Each press nudges the command; press repeatedly to go faster.
(Arrow keys are used instead of WASD because WASD is reserved by the
MuJoCo viewer itself for things like toggling the grid.)

A separate "Go2 control" window also opens with two draggable on-screen
sticks (MOVE for vx/vy, TURN for wz -- both spring back to center on
release), jump/handshake buttons, and a live vx/vy/wz/state readout --
use it instead of, or alongside, the keyboard.
Requires: pip install mujoco, and mujoco_menagerie cloned next to this file.
"""
import time
import tkinter as tk
import numpy as np
import mujoco
import mujoco.viewer

# ---------------------------------------------------------------- geometry
L2 = L3 = 0.213                       # thigh, calf length [m]
D = 0.0955                            # lateral hip->thigh offset [m]
STAND_H = 0.27                        # nominal hip height above foot [m]
LEGS = ["FL", "FR", "RL", "RR"]       # actuator order in the Menagerie model
HIP_XY = {                            # hip position in trunk frame, + offset sign
    "FL": ( 0.1934,  0.0465, +1), "FR": ( 0.1934, -0.0465, -1),
    "RL": (-0.1934,  0.0465, +1), "RR": (-0.1934, -0.0465, -1),
}
JUMP_PROFILE = [                      # (name, duration, target fwd-x, target hip height)
    ("crouch", 0.15,  0.00, 0.20),    # load the legs (kept shallow: deeper folds the knee low
                                       # enough to clip the ground before the foot does)
    ("thrust", 0.07, -0.08, 0.36),    # explosive + short: sweep back to drive the body forward
    ("flight", 0.30,  0.05, 0.22),    # airborne, tucked, swinging forward for landing (kept
                                       # close to neutral: combining a big forward reach with a
                                       # low height folds the knee down near the ground -- see
                                       # the clearance check below if you retune these numbers)
    ("land",   0.15,  0.00, STAND_H), # recover to nominal stance
]
JUMP_REAR_LEAD = 0.05                 # rear legs start each jump phase this much sooner than
                                       # front, so both pairs finish thrust and leave the ground
                                       # together instead of the rear lagging behind and doing
                                       # an extra ground contact ("bounce") to catch up
FL_SUPPORT_GAIN = 1.15                # front-left runs a little stiffer than the other legs,
                                       # always, to help keep that corner of the robot from
                                       # sagging and raise it up a bit
SHAKE_LEG = "FR"                      # which paw is offered
SHAKE_LEG_GAIN = 4.0                  # extra stiffness for the raised leg, so it can
                                       # overcome residual body-weight load and actually lift,
                                       # and hold the reach below against its own leg weight
                                       # (a plain position PD droops under load otherwise)
STANCE_WIDEN = 0.045                  # base outward foot spread for the front-left support leg [m]
                                       # (Go2's stance is only ~9cm wide, so 3-leg support
                                       #  needs a wider base or it tips toward the raised paw --
                                       #  widened further here since the pose below is aggressive)
FL_EXTRA_WIDEN = 0.03                 # front-left bends out further still, matching the
                                       # reference pose (on top of STANCE_WIDEN above)
FL_STRETCH = 0.08                     # front-left also extends beyond normal stance height,
                                       # pushing that corner up to raise the robot's front end
                                       # (checked against the knee's joint limit -- see below;
                                       #  ~0.09 is about where it starts hitting the stop)
FL_GAIN = 2.0                         # extra stiffness for front-left during handshake -- it's
                                       # extending against load to lift the front, and the
                                       # blanket 1.3x boost isn't enough on its own
REAR_CROUCH = 0.06                    # rear legs crouch down instead, per the same reference
                                       # pose (bends the knee/hip more to lower the body's rear
                                       # end -- not a lateral shift)
REAR_GAIN = 2.0                       # extra stiffness for the rear legs during handshake --
                                       # they're bearing weight while also crouching lower, and
                                       # the blanket 1.3x boost isn't enough to overcome that load
HANDSHAKE_LIFT_H  = 0.06              # raised-paw height (below hip) [m] -- dramatic raise,
                                       # paw swung up near shoulder height
HANDSHAKE_FWD_X   = 0.25              # how far the paw reaches forward [m] -- this is what
                                       # drives the shoulder (front-hip) pitch angle in this
                                       # pose; checked against the knee/hip joint ranges at this
                                       # reach + HANDSHAKE_LIFT_H, still comfortably clear
# sequenced handshake: rear legs bend in, THEN front-left stretches out, THEN the paw
# raises and holds -- each stage completes before the next one starts
HANDSHAKE_REAR_T  = 0.25              # 1: rear legs bend inward
HANDSHAKE_FL_T    = 0.25              # 2: front-left stretches outward
HANDSHAKE_LIFT_T  = 0.50              # 3: front-right paw raises
HANDSHAKE_HOLD_T  = 1.50              # 4: hold the paw up
HANDSHAKE_LOWER_T = 0.35              # 5: everything relaxes back to neutral together
# lie down: all 4 legs crouch low and splay outward -- front legs forward, rear legs
# backward -- like a resting/sphinx pose.
# note: knee fold is capped by lateral splay + forward reach, NOT by LIE_H -- at the old
# LIE_SPLAY=0.12/LIE_FWD=0.08, the knee maxed out around -2.12 rad no matter how low LIE_H
# went (nowhere near its actual -2.7227 rad limit), because splay+reach alone already used
# up most of the leg's extension budget. Traded some splay for a properly tucked knee below.
LIE_H = 0.03                           # hip height when fully lying down [m]
LIE_SPLAY = 0.07                       # extra lateral spread for the front legs [m]
LIE_SPLAY_REAR = 0.03               # rear legs splay out less than the front [m]
LIE_FWD = 0.08                         # front legs reach forward / rear legs reach back [m]
LIE_RATE = 0.6                         # how fast lie_frac moves per second (~1.7s transition)
LIE_GAIN = 1.4                         # extra stiffness while lying down/standing back up
# leg stand: front legs PUSH down/back against the ground first (like the jump's thrust --
# the ground reaction is what actually rotates the body up, not just commanding a lifted
# pose), THEN lift into a forward reaching "arms" pose. Rear legs widen for a bigger 2-foot
# base and run stiffer since they carry the whole robot alone. Still no real balance feedback,
# so don't expect a stable hold -- this just gives it an actual chance to rise instead of
# faceplanting immediately.
LEGSTAND_PUSH_T = 0.12                 # front legs push against the ground for this long
LEGSTAND_PUSH_X = -0.10                # backward sweep during the push (drives body up/back)
LEGSTAND_PUSH_H = 0.36                 # front legs extend beyond stance height during the push
                                        # (checked reach vs. knee limit same as the jump thrust:
                                        #  ~0.374m, safely under the ~0.389m ceiling)
LEGSTAND_PUSH_GAIN = 1.6               # extra push force, same idea as the jump's thrust boost
LEGSTAND_RAISE_T = 0.35                # then lift into the reaching pose over this long
LEGSTAND_LOWER_T = 0.30                # time to ease back down when toggled off
LEGSTAND_FRONT_H = 0.08                # front paws' raised height (below hip) [m], once risen
LEGSTAND_FRONT_FWD = 0.20              # front paws reach forward/up [m] -- reaching well out
                                        # in front like arms, per the reference pose; checked
                                        # against the knee/hip joint ranges at this reach +
                                        # LEGSTAND_FRONT_H, still comfortably clear
LEGSTAND_REAR_WIDEN = 0.03             # rear legs widen for a bigger 2-foot support base [m]
LEGSTAND_RATE = 0.5                    # how fast the rear-leg widen amount moves per second
LEGSTAND_GAIN = 2.5                    # rear legs carry the whole robot alone now
VX_STEP, VY_STEP, WZ_STEP = 0.3, 0.25, 0.9
VX_MAX,  VY_MAX,  WZ_MAX  = 1.0, 0.5, 3.0
GLFW_UP, GLFW_DOWN, GLFW_LEFT, GLFW_RIGHT = 265, 264, 263, 262

def leg_ik(p, d):
    """Foot position (hip frame: x fwd, y left, z up) -> (abduction, hip, knee).

    In plain words: given where we want a foot to be, this works out the 3
    joint angles needed to put it there (inverse kinematics). First it finds
    the sideways (abduction) angle, then treats the leg as a simple two-bone
    arm (thigh + calf) to solve the hip and knee angles via the law of cosines.
    """
    px, py, pz = p
    zp = -np.sqrt(max(py*py + pz*pz - d*d, 1e-9))     # leg-plane z (below hip)
    q1 = np.arctan2(pz, py) - np.arctan2(zp, d)       # abduction: sideways swing angle
    X, Z = -px, -zp                                   # foot position within the leg's own plane
    c3 = (X*X + Z*Z - L2*L2 - L3*L3) / (2*L2*L3)      # law of cosines for the knee angle
    q3 = -np.arccos(np.clip(c3, -1.0, 1.0))           # knee is always negative
    q2 = np.arctan2(X, Z) - np.arctan2(L3*np.sin(q3), L2 + L3*np.cos(q3))  # hip pitch angle
    return q1, q2, q3

# ---------------------------------------------------------------- gait
class TrotController:
    """Decides where every foot should be, frame by frame.

    Normally it runs an open-loop trot: diagonal leg pairs (FL+RR, FR+RL)
    alternate between "stance" (foot on the ground, pushing) and "swing"
    (foot lifted, stepping forward) every half period (T/2). "Open-loop"
    means it just follows a fixed timed pattern -- it doesn't sense whether
    the robot is actually balanced. On top of the trot, it can also switch
    into one of several scripted tricks (jump, handshake, lie down, leg
    stand), which temporarily take over what the feet do.
    """

    def __init__(self, dt, T=0.4, lift=0.06, kp=120.0, kd=6.0):
        self.dt, self.T, self.lift = dt, T, lift
        self.kp, self.kd = kp, kd
        self.phase = 0.0
        self.cmd = np.zeros(3)            # filtered [vx, vy, wz]
        self.cmd_target = np.zeros(3)     # set by keyboard
        self.offset = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}
        self.jumping = False
        self.landing = False
        self.thrusting = False
        self.jump_clock = 0.0
        self.shaking = False
        self.shake_clock = 0.0
        self.lying_down = False
        self.lie_frac = 0.0
        self.standing_tall = False
        self.legstand_frac = 0.0
        self.legstand_clock = 0.0
        self.legstand_pushing = False
        self.legstand_x = 0.0
        self.legstand_h = STAND_H
        self._legstand_lower_from_x = 0.0
        self._legstand_lower_from_h = STAND_H

    def _busy(self):
        # true if any other exclusive trick is active or mid-transition
        return (self.jumping or self.shaking or self.lying_down or self.lie_frac > 0.0
                or self.standing_tall or self.legstand_frac > 0.0)

    def start_jump(self):
        if not self._busy():
            self.jumping = True
            self.jump_clock = 0.0

    def start_shake(self):
        if not self._busy():
            self.shaking = True
            self.shake_clock = 0.0

    def toggle_lie(self):
        if not self.jumping and not self.shaking and not self.standing_tall and self.legstand_frac == 0.0:
            self.lying_down = not self.lying_down

    def toggle_legstand(self):
        if not self.jumping and not self.shaking and not self.lying_down and self.lie_frac == 0.0:
            self.standing_tall = not self.standing_tall
            if not self.standing_tall:              # starting to lower: ease from wherever we are
                self._legstand_lower_from_x = self.legstand_x
                self._legstand_lower_from_h = self.legstand_h
            self.legstand_clock = 0.0

    def _lie_pose(self):
        # eases lie_frac toward 1.0 (lying) or 0.0 (standing), at a fixed rate per second
        target = 1.0 if self.lying_down else 0.0
        self.lie_frac += np.clip(target - self.lie_frac, -LIE_RATE*self.dt, LIE_RATE*self.dt)
        return self.lie_frac

    def _legstand_pose(self):
        # rear-leg widen amount eases smoothly toward 0/1 regardless of direction
        target = 1.0 if self.standing_tall else 0.0
        self.legstand_frac += np.clip(target - self.legstand_frac,
                                       -LEGSTAND_RATE*self.dt, LEGSTAND_RATE*self.dt)

        if self.standing_tall:
            # front legs: push against the ground first, THEN lift into the reaching pose
            self.legstand_clock += self.dt
            t = self.legstand_clock
            if t < LEGSTAND_PUSH_T:
                self.legstand_pushing = True
                s = t/LEGSTAND_PUSH_T
                self.legstand_x = LEGSTAND_PUSH_X*s
                self.legstand_h = STAND_H + (LEGSTAND_PUSH_H - STAND_H)*s
            else:
                self.legstand_pushing = False
                s = min(1.0, (t - LEGSTAND_PUSH_T)/LEGSTAND_RAISE_T)
                self.legstand_x = LEGSTAND_PUSH_X + (LEGSTAND_FRONT_FWD - LEGSTAND_PUSH_X)*s
                self.legstand_h = LEGSTAND_PUSH_H + (LEGSTAND_FRONT_H - LEGSTAND_PUSH_H)*s
        else:
            # front legs: just ease back down to neutral, no push needed for that
            self.legstand_pushing = False
            self.legstand_clock += self.dt
            s = min(1.0, self.legstand_clock/LEGSTAND_LOWER_T)
            self.legstand_x = self._legstand_lower_from_x*(1 - s)
            self.legstand_h = self._legstand_lower_from_h + (STAND_H - self._legstand_lower_from_h)*s

        return self.legstand_frac, self.legstand_x, self.legstand_h

    def _shake_pose(self):
        # returns (rear_frac, fl_frac, raise_frac), each 0->1, completed in sequence:
        # rear bends in, then front-left stretches out, then the paw raises and holds
        self.shake_clock += self.dt
        t = self.shake_clock

        t_rear = HANDSHAKE_REAR_T
        t_fl   = t_rear + HANDSHAKE_FL_T
        t_lift = t_fl + HANDSHAKE_LIFT_T
        t_hold = t_lift + HANDSHAKE_HOLD_T
        t_total = t_hold + HANDSHAKE_LOWER_T

        if t >= t_total:
            self.shaking = False
            return 0.0, 0.0, 0.0

        rear   = min(1.0, t / t_rear)
        fl     = min(1.0, max(0.0, t - t_rear) / HANDSHAKE_FL_T)
        raise_ = min(1.0, max(0.0, t - t_fl) / HANDSHAKE_LIFT_T)
        if t > t_hold:                       # lower: relax everything back together
            relax = (t - t_hold) / HANDSHAKE_LOWER_T
            rear = fl = raise_ = 1.0 - relax
        return rear, fl, raise_

    def _jump_pose(self, lead=0.0):
        # walk the timed phase table, linearly interpolating (fwd-x, hip height).
        # `lead` fast-forwards this leg's own clock (used to give the rear legs a head start);
        # only the canonical (lead=0, front-leg) call drives the shared jump/landing state.
        t, x0, h0 = max(0.0, self.jump_clock + lead), 0.0, STAND_H
        for name, dur, x1, h1 in JUMP_PROFILE:
            if t < dur:
                if lead == 0.0:
                    self.thrusting = (name == "thrust")
                    self.landing = (name == "land")
                s = t/dur
                return x0 + (x1 - x0)*s, h0 + (h1 - h0)*s
            t -= dur
            x0, h0 = x1, h1
        if lead == 0.0:
            self.jumping = self.landing = self.thrusting = False
            self.phase = 0.0              # clean handoff back to cyclic trot
        return 0.0, STAND_H

    def _desired_joints(self):
        """Work out where all 12 joints should be *right now*.

        Checks which trick (if any) is active and, if so, hands off to that
        trick's own pose logic. If nothing special is happening, it runs the
        normal walking gait at the bottom instead. Either way, the result is
        a target foot position per leg, turned into joint angles via leg_ik.
        """
        if self.jumping:
            self.jump_clock += self.dt
            q = []
            for leg in LEGS:
                _, _, sgn = HIP_XY[leg]
                lead = JUMP_REAR_LEAD if leg in ("RL", "RR") else 0.0
                x, h = self._jump_pose(lead)
                q.extend(leg_ik(np.array([x, sgn*D, -h]), sgn*D))
            return np.array(q)

        if self.shaking:
            rear, fl, raise_ = self._shake_pose()
            q = []
            for leg in LEGS:
                _, _, sgn = HIP_XY[leg]
                if leg == SHAKE_LEG:
                    x = HANDSHAKE_FWD_X*raise_
                    z = -(STAND_H + (HANDSHAKE_LIFT_H - STAND_H)*raise_)
                    foot = np.array([x, sgn*D, z])
                elif leg == "FL":
                    # front-left bends outward and stretches taller, raising the front end
                    foot = np.array([0.0, sgn*(D + (STANCE_WIDEN + FL_EXTRA_WIDEN)*fl),
                                      -(STAND_H + FL_STRETCH*fl)])
                else:
                    # rear legs crouch down instead -- bends more to lower the body's rear end
                    foot = np.array([0.0, sgn*D, -(STAND_H - REAR_CROUCH*rear)])
                q.extend(leg_ik(foot, sgn*D))   # ik uses the fixed hip offset, not the target
            return np.array(q)

        if self.lying_down or self.lie_frac > 0.0:
            frac = self._lie_pose()
            q = []
            for leg in LEGS:
                _, _, sgn = HIP_XY[leg]
                is_front = leg in ("FL", "FR")
                fwd = LIE_FWD if is_front else -LIE_FWD   # front out, rear back
                splay = LIE_SPLAY if is_front else LIE_SPLAY_REAR
                foot = np.array([fwd*frac, sgn*(D + splay*frac),
                                  -(STAND_H - (STAND_H - LIE_H)*frac)])
                q.extend(leg_ik(foot, sgn*D))
            return np.array(q)

        if self.standing_tall or self.legstand_frac > 0.0:
            frac, fx, fh = self._legstand_pose()
            q = []
            for leg in LEGS:
                _, _, sgn = HIP_XY[leg]
                if leg in ("FL", "FR"):
                    # push against the ground first, then lift into the reaching pose
                    foot = np.array([fx, sgn*D, -fh])
                else:
                    # rear legs widen for a bigger single-pair support base
                    foot = np.array([0.0, sgn*(D + LEGSTAND_REAR_WIDEN*frac), -STAND_H])
                q.extend(leg_ik(foot, sgn*D))
            return np.array(q)

        # slew-limit commands so the gait doesn't jerk on key presses
        self.cmd += np.clip(self.cmd_target - self.cmd, -2*self.dt, 2*self.dt)
        vx, vy, wz = self.cmd
        moving = np.linalg.norm(self.cmd) > 0.02
        if moving:
            self.phase = (self.phase + self.dt/self.T) % 1.0

        q = []
        for leg in LEGS:
            hx, hy, sgn = HIP_XY[leg]
            # velocity this hip must realize: v_body + w x r_hip
            vfx = vx - wz*hy
            vfy = vy + wz*hx
            half_x = 0.5*vfx*(self.T/2)          # half step length
            half_y = 0.5*vfy*(self.T/2)
            ph = (self.phase + self.offset[leg]) % 1.0

            if not moving:                       # stand
                foot = np.array([0.0, sgn*D, -STAND_H])
            elif ph < 0.5:                       # stance: sweep foot backward
                s = ph/0.5
                foot = np.array([half_x*(1-2*s),
                                 sgn*D + half_y*(1-2*s),
                                 -STAND_H])
            else:                                # swing: return forward, lifted
                s = (ph-0.5)/0.5
                foot = np.array([half_x*(2*s-1),
                                 sgn*D + half_y*(2*s-1),
                                 -STAND_H + self.lift*np.sin(np.pi*s)])
            q.extend(leg_ik(foot, sgn*D))
        return np.array(q)

    def torques(self, data):
        """Turn target joint angles into actual motor torques.

        Uses a PD controller (Proportional-Derivative): push each joint
        toward its target (q_des) proportional to how far off it is (kp
        term), and resist fast movement to avoid overshoot/oscillation (kd
        term). kp/kd are boosted for certain legs during tricks -- e.g. a
        leg carrying extra load, or pushing off hard -- so it can keep up.
        """
        q_des = self._desired_joints()
        kp_mult = np.ones(12)
        kd_mult = np.ones(12)
        if self.landing:
            kd_mult[:] = 1.5                            # cushion touchdown
        elif self.thrusting:
            kp_mult[:] = 1.6                            # explosive push-off
            kd_mult[:] = 1.6                            # matched damping -- kp alone here
                                                          # under-damps the leg into overshooting
                                                          # its target, swinging the knee too low
        elif self.shaking:
            kp_mult[:] = kd_mult[:] = 1.3                # stiffer 3-leg support
            i = LEGS.index(SHAKE_LEG)*3
            kp_mult[i:i+3] = kd_mult[i:i+3] = SHAKE_LEG_GAIN
            for rl in ("RL", "RR"):
                k = LEGS.index(rl)*3
                kp_mult[k:k+3] = kd_mult[k:k+3] = REAR_GAIN
            j0 = LEGS.index("FL")*3
            kp_mult[j0:j0+3] = kd_mult[j0:j0+3] = FL_GAIN
        elif self.lying_down or self.lie_frac > 0.0:
            kp_mult[:] = kd_mult[:] = LIE_GAIN           # extra push to stand back up from flat
        elif self.standing_tall or self.legstand_frac > 0.0:
            for rl in ("RL", "RR"):
                k = LEGS.index(rl)*3
                kp_mult[k:k+3] = kd_mult[k:k+3] = LEGSTAND_GAIN
            if self.legstand_pushing:
                for fl in ("FL", "FR"):
                    m = LEGS.index(fl)*3
                    kp_mult[m:m+3] = kd_mult[m:m+3] = LEGSTAND_PUSH_GAIN
        j = LEGS.index("FL")*3
        kp_mult[j:j+3] *= FL_SUPPORT_GAIN   # front-left runs a little stiffer everywhere, to
                                             # help hold that corner of the robot up
        kp, kd = self.kp*kp_mult, self.kd*kd_mult
        n = q_des.size   # robot's own joint count -- stop there, ignoring any free-body props after it
        return kp*(q_des - data.qpos[7:7+n]) - kd*data.qvel[6:6+n]

# ---------------------------------------------------------------- main
# Load the robot (and scene/props) from the MuJoCo model file, then put it
# into its starting pose (keyframe 0) before the simulation begins.
model = mujoco.MjModel.from_xml_path("mujoco_menagerie/unitree_go2/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
n_robot_q = 7 + len(LEGS)*3          # robot's own qpos length (base + 12 joints)
data.qpos[n_robot_q:] = model.qpos0[n_robot_q:]   # props: authored positions, not the keyframe's zero-padding
mujoco.mj_forward(model, data)       # recompute physics quantities (contacts, etc.) for this pose

ctl = TrotController(model.opt.timestep)

# Small helper functions that change what the robot is being told to do.
# Shared by both the keyboard and the on-screen panel, so the two can't drift apart.
def nudge_x(sign):  ctl.cmd_target[0] = np.clip(ctl.cmd_target[0] + sign*VX_STEP, -VX_MAX, VX_MAX)
def nudge_y(sign):  ctl.cmd_target[1] = np.clip(ctl.cmd_target[1] + sign*VY_STEP, -VY_MAX, VY_MAX)
def nudge_wz(sign): ctl.cmd_target[2] = np.clip(ctl.cmd_target[2] + sign*WZ_STEP, -WZ_MAX, WZ_MAX)
def stop_all():      ctl.cmd_target[:] = 0.0

def reset_sim():
    """Put the robot and the controller back to their starting state."""
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[n_robot_q:] = model.qpos0[n_robot_q:]   # props back to their authored positions
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    ctl.__init__(model.opt.timestep)                  # clear jump/handshake/movement state too

def key_callback(keycode):
    """Called by the MuJoCo viewer whenever a key is pressed; maps keys to actions above."""
    c = chr(keycode) if 0 <= keycode < 256 else ""
    if   keycode == GLFW_UP:    nudge_x(+1)
    elif keycode == GLFW_DOWN:  nudge_x(-1)
    elif keycode == GLFW_LEFT:  nudge_y(+1)
    elif keycode == GLFW_RIGHT: nudge_y(-1)
    elif c == "Q": nudge_wz(+1)
    elif c == "E": nudge_wz(-1)
    elif c == "J": ctl.start_jump(); print("jump!"); return
    elif c == "H": ctl.start_shake(); print("handshake!"); return
    elif c == "L": ctl.toggle_lie(); print("lie down!" if ctl.lying_down else "stand up!"); return
    elif c == "T": ctl.toggle_legstand(); print("leg stand!" if ctl.standing_tall else "drop down!"); return
    elif c == "R": reset_sim(); print("reset!"); return
    elif keycode == 32: stop_all()         # SPACE = stop

# ------------------------------------------------------------ on-screen panel
# Builds a small separate window (using Tk, Python's built-in GUI toolkit)
# with two draggable joysticks, trick buttons, and a status readout. It's
# just an alternative to the keyboard -- both control the same `ctl` object.
STATUS_FONT = ("Consolas", 16)
BUTTON_FONT = ("Segoe UI", 13, "bold")
LABEL_FONT  = ("Segoe UI", 10, "bold")

BG, PANEL_BG, TEXT   = "#1e1e24", "#2a2a33", "#e8e8ec"
JOY_BASE, JOY_KNOB    = "#3a3a45", "#4da3ff"
JUMP_CLR, HAND_CLR    = "#43aa8b", "#f4a261"
STOP_CLR, RESET_CLR   = "#e63946", "#6c757d"
LIE_CLR               = "#9d4edd"
LEGSTAND_CLR          = "#d62828"

JOY_SIZE, JOY_R, KNOB_R = 170, 65, 24

def _btn(parent, text, color, cmd, width=9):
    return tk.Button(parent, text=text, font=BUTTON_FONT, command=cmd, width=width,
                      bg=color, fg="white", activebackground=color, activeforeground="white",
                      relief="flat", bd=0, padx=6, pady=8)

root = tk.Tk()
root.title("Go2 control")
root.attributes("-topmost", True)
root.configure(bg=BG)

status_var = tk.StringVar()
tk.Label(root, textvariable=status_var, font=STATUS_FONT, justify="left", anchor="w",
          bg=BG, fg=TEXT).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(10, 6))

# --- joystick: drag it around to set vx/vy; it springs back to center on release
joy_frame = tk.Frame(root, bg=PANEL_BG, padx=6, pady=4)
joy_frame.grid(row=1, column=0, padx=10, pady=6)
tk.Label(joy_frame, text="MOVE", font=LABEL_FONT, bg=PANEL_BG, fg=TEXT).pack(pady=(0, 4))
joy = tk.Canvas(joy_frame, width=JOY_SIZE, height=JOY_SIZE, bg=PANEL_BG, highlightthickness=0)
joy.pack()
jcx = jcy = JOY_SIZE/2
joy.create_oval(jcx-JOY_R, jcy-JOY_R, jcx+JOY_R, jcy+JOY_R, fill=JOY_BASE, outline="")
joy.create_line(jcx-JOY_R, jcy, jcx+JOY_R, jcy, fill="#55555f")
joy.create_line(jcx, jcy-JOY_R, jcx, jcy+JOY_R, fill="#55555f")
knob = joy.create_oval(jcx-KNOB_R, jcy-KNOB_R, jcx+KNOB_R, jcy+KNOB_R, fill=JOY_KNOB, outline="")

def _joy_drag(event):
    dx, dy = event.x - jcx, event.y - jcy
    dist = (dx*dx + dy*dy) ** 0.5
    if dist > JOY_R:
        dx, dy = dx*JOY_R/dist, dy*JOY_R/dist
    joy.coords(knob, jcx+dx-KNOB_R, jcy+dy-KNOB_R, jcx+dx+KNOB_R, jcy+dy+KNOB_R)
    ctl.cmd_target[0] = -dy/JOY_R * VX_MAX        # up   = forward
    ctl.cmd_target[1] = -dx/JOY_R * VY_MAX        # left = +vy

def _joy_release(_event):
    joy.coords(knob, jcx-KNOB_R, jcy-KNOB_R, jcx+KNOB_R, jcy+KNOB_R)
    ctl.cmd_target[0] = 0.0
    ctl.cmd_target[1] = 0.0

joy.bind("<Button-1>", _joy_drag)
joy.bind("<B1-Motion>", _joy_drag)
joy.bind("<ButtonRelease-1>", _joy_release)

# --- turn: a horizontal rudder-style stick; drag right = turn right, springs back on release
TURN_R = JOY_R    # same travel radius as MOVE, so full deflection means "matched" top speed

turn_frame = tk.Frame(root, bg=PANEL_BG, padx=6, pady=4)
turn_frame.grid(row=1, column=1, padx=10, pady=6, sticky="ns")
tk.Label(turn_frame, text="TURN", font=LABEL_FONT, bg=PANEL_BG, fg=TEXT).pack(pady=(0, 4))
turn_joy = tk.Canvas(turn_frame, width=JOY_SIZE, height=JOY_SIZE, bg=PANEL_BG, highlightthickness=0)
turn_joy.pack()
tcx = tcy = JOY_SIZE/2
turn_joy.create_oval(tcx-TURN_R, tcy-18, tcx+TURN_R, tcy+18, fill=JOY_BASE, outline="")
turn_joy.create_line(tcx-TURN_R, tcy, tcx+TURN_R, tcy, fill="#55555f")
turn_knob = turn_joy.create_oval(tcx-KNOB_R, tcy-KNOB_R, tcx+KNOB_R, tcy+KNOB_R, fill=JOY_KNOB, outline="")

def _turn_drag(event):
    dx = max(-TURN_R, min(TURN_R, event.x - tcx))
    turn_joy.coords(turn_knob, tcx+dx-KNOB_R, tcy-KNOB_R, tcx+dx+KNOB_R, tcy+KNOB_R)
    ctl.cmd_target[2] = -dx/TURN_R * WZ_MAX      # drag right = turn right

def _turn_release(_event):
    turn_joy.coords(turn_knob, tcx-KNOB_R, tcy-KNOB_R, tcx+KNOB_R, tcy+KNOB_R)
    ctl.cmd_target[2] = 0.0

turn_joy.bind("<Button-1>", _turn_drag)
turn_joy.bind("<B1-Motion>", _turn_drag)
turn_joy.bind("<ButtonRelease-1>", _turn_release)

actions = tk.Frame(root, bg=PANEL_BG, padx=6, pady=4)
actions.grid(row=1, column=2, padx=10, pady=6, sticky="ns")
tk.Label(actions, text="TRICKS", font=LABEL_FONT, bg=PANEL_BG, fg=TEXT).grid(row=0, column=0, pady=(0, 4))
_btn(actions, "Jump", JUMP_CLR, lambda: (ctl.start_jump(), print("jump!"))).grid(row=1, column=0, pady=3)
_btn(actions, "Handshake", HAND_CLR, lambda: (ctl.start_shake(), print("handshake!"))).grid(row=2, column=0, pady=3)
_btn(actions, "Lie Down", LIE_CLR,
     lambda: (ctl.toggle_lie(), print("lie down!" if ctl.lying_down else "stand up!"))).grid(row=3, column=0, pady=3)
_btn(actions, "Leg Stand", LEGSTAND_CLR,
     lambda: (ctl.toggle_legstand(), print("leg stand!" if ctl.standing_tall else "drop down!"))).grid(row=4, column=0, pady=3)

_btn(root, "STOP", STOP_CLR, stop_all, width=18).grid(row=2, column=0, columnspan=2, padx=10, pady=(4, 10), sticky="we")
_btn(root, "Reset", RESET_CLR, lambda: (reset_sim(), print("reset!")), width=9).grid(row=2, column=2, padx=10, pady=(4, 10), sticky="we")

gui_alive = True
def refresh_status():
    """Update the on-screen panel's text with the current speed/trick/sensor readout."""
    t = ctl.cmd
    state = ("jump" if ctl.jumping else
             "handshake" if ctl.shaking else
             "lying down" if ctl.lying_down else
             "getting up" if ctl.lie_frac > 0.0 else
             "leg stand" if ctl.standing_tall else
             "dropping down" if ctl.legstand_frac > 0.0 else
             "walk" if np.linalg.norm(t) > 0.02 else "stand")
    front_range = data.sensor('front_range').data[0]   # meters to nearest object ahead, -1 if none within 5m
    range_str = f"{front_range:.2f}m" if front_range >= 0 else "clear"
    status_var.set(f"vx={t[0]:+.2f}  vy={t[1]:+.2f}  wz={t[2]:+.2f}\nstate: {state}\n"
                    f"front sensor: {range_str}")

# -------------------------------------------------------------- main loop
# Opens the 3D viewer window, then repeats forever, once per physics step:
# 1) ask the controller for motor torques, 2) advance the physics by one
# timestep, 3) redraw the viewer, 4) occasionally refresh the Tk panel too.
with mujoco.viewer.launch_passive(
    model, data,
    key_callback=key_callback,
    show_left_ui=False,
    show_right_ui=False,
) as viewer:
    last_gui = 0.0
    while viewer.is_running():
        t0 = time.time()
        data.ctrl[:] = ctl.torques(data)
        mujoco.mj_step(model, data)
        viewer.sync()

        if gui_alive and t0 - last_gui >= 0.03:      # ~30 Hz, independent of sim rate
            try:
                refresh_status()
                root.update_idletasks()
                root.update()
            except tk.TclError:
                gui_alive = False                     # panel window was closed
            last_gui = t0

        dt = model.opt.timestep - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)