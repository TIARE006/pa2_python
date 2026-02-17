"""
ME5463 Programming Assignment 2 - Question 2: Student Skeleton
Forward Kinematics of the UR5 Robot from URDF
"""

import os
import numpy as np
import modern_robotics as mr
from urdf_parser_py.urdf import URDF

np.set_printoptions(precision=4, suppress=True)


# =============================================================================
# Helper: RPY → Rotation Matrix  (DO NOT MODIFY)
# =============================================================================
def rpy_to_rotation(roll, pitch, yaw):
    """Convert roll-pitch-yaw angles to a rotation matrix: R = Rz(yaw) · Ry(pitch) · Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [  -sp,           cp*sr,            cp*cr   ]])


def joint_transform(joint):
    """Build the 4×4 homogeneous transform from a URDF joint's origin."""
    xyz = np.array(joint.origin.xyz)
    rpy = joint.origin.rpy
    R = rpy_to_rotation(*rpy)
    return np.block([[R, xyz.reshape(3, 1)],
                     [np.zeros((1, 3)), np.ones((1, 1))]])


# =============================================================================
# Load URDF (DO NOT MODIFY)
# =============================================================================
urdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'ur5.urdf')
robot = URDF.from_xml_file(urdf_path)

# Separate actuated joints (continuous/revolute) from all kinematic joints
actuated_joints = [j for j in robot.joints if j.type in ('continuous', 'revolute')]
# All joints except world_joint (needed for computing M)
kinematic_joints = [j for j in robot.joints if j.name != 'world_joint']
num_joints = len(actuated_joints)  # 6

print("=" * 60)
print("  UR5 Joint Data from URDF")
print("=" * 60)
for j in robot.joints:
    print(f"  {j.name:15s}  type={j.type:12s}  xyz={j.origin.xyz}  axis={j.axis}")
print()


# =============================================================================
# Step 1: Home Configuration M
# =============================================================================
# M = product of joint origin transforms (at theta=0) from base {s} to ee {b}
M = np.eye(4)
for j in kinematic_joints:
    M = M @ joint_transform(j)

print("=" * 60)
print("  Step 1: Home Configuration M")
print("=" * 60)
print(f"M =\n{M}\n")


# =============================================================================
# Step 2: Space-Frame Screw Axes (Slist)
# =============================================================================
Slist = np.zeros((6, num_joints))

T_current = np.eye(4)  # T_{s->joint_i} at home (maps joint coords to space coords)
for i, j in enumerate(actuated_joints):
    T_current = T_current @ joint_transform(j)

    R_current = T_current[:3, :3]
    q_space = T_current[:3, 3]

    omega_local = np.array(j.axis, dtype=float)
    omega_space = R_current @ omega_local

    v_space = -np.cross(omega_space, q_space)  # pitch = 0 for revolute/continuous
    Slist[:, i] = np.hstack((omega_space, v_space))

print("=" * 60)
print("  Step 2: Screw Axes in Space Frame (Slist)")
print("=" * 60)
for i in range(num_joints):
    print(f"  S{i+1} = {Slist[:, i]}")
print()


# =============================================================================
# Step 3 — Task (a): Compute Forward Kinematics
# =============================================================================
# Configuration 1: θ = [0, 0, 0, 0, 0, 0]  (home position)
theta1 = np.zeros(num_joints)
T1 = mr.FKinSpace(M, Slist, theta1)
R1, p1 = mr.TransToRp(T1)

print("=" * 60)
print("  Task (a): Forward Kinematics")
print("=" * 60)
print(f"θ₁ = {theta1}")
print(f"T1 =\n{T1}")
print(f"R1 =\n{R1}")
print(f"p1 = {p1}\n")

# Configuration 2: θ = [π/3, π/2, -π/6, π/4, π/2, π/3]
theta2 = np.array([np.pi/3, np.pi/2, -np.pi/6, np.pi/4, np.pi/2, np.pi/3])
T2 = mr.FKinSpace(M, Slist, theta2)
R2, p2 = mr.TransToRp(T2)

print(f"θ₂ = {theta2}")
print(f"T2 =\n{T2}")
print(f"R2 =\n{R2}")
print(f"p2 = {p2}\n")


# =============================================================================
# Step 4 — Task (b): End-Effector Tip Position
# =============================================================================
pb = np.array([-0.3, 0.1, 0.5])
pb_h = np.append(pb, 1.0)

pt1 = (T1 @ pb_h)[:3]
pt2 = (T2 @ pb_h)[:3]

print("=" * 60)
print("  Task (b): End-Effector Tip Position in Space Frame")
print("=" * 60)
print(f"pb (body frame) = {pb}")
print(f"pt1 (at θ₁) = {pt1}")
print(f"pt2 (at θ₂) = {pt2}")

print("check T1==M:", np.allclose(T1, M))
print("check R2 orthonormal:", np.allclose(R2.T @ R2, np.eye(3), atol=1e-6), "det=", np.linalg.det(R2))
