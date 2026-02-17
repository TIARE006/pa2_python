"""
ME5463 Programming Assignment 2 - Question 1: Student Skeleton
Forward Kinematics using FKinSpace and FKinBody

Complete the TODO sections to compute the end-effector configuration of the
3-joint robot arm using the Product of Exponentials (POE) formula.

Robot Description (same as PA1):
    Joint 1: Screw joint about z-axis at the origin, pitch h = 2 cm/rad
    Joint 2: Revolute joint about y-axis
    Joint 3: Revolute joint about x-axis
    End-effector: fixed offset from frame {3}

Submission Requirements:
    1. Complete all TODO sections
    2. Run the script to verify your T_sb(4) matches the PA1 result
    3. Submit this code and a brief report with your results

Reference: Lynch & Park, Modern Robotics, Chapter 4
"""

import numpy as np
import modern_robotics as mr

np.set_printoptions(precision=4, suppress=True)


# =============================================================================
# Robot Parameters (DO NOT MODIFY)
# =============================================================================
L1 = 10   # cm — height of first link
L2 = 5    # cm — length of second link
L3 = 5    # cm — length of third link
L4 = 3    # cm — end-effector offset

h = 2     # cm/rad — screw pitch (linear displacement per radian)

omega1 = np.pi / 4    # rad/s — joint 1 angular velocity
omega2 = np.pi / 8    # rad/s — joint 2 angular velocity
omega3 = -np.pi / 4   # rad/s — joint 3 angular velocity

t = 4    # s — evaluation time


# =============================================================================
# Step 1: Home Configuration M
# =============================================================================
# Determine the home configuration M ∈ SE(3) at θ = 0.
#
# From the figure (same as PA1):
#   - Orientation of {b} relative to {s} at home: +90° about z (Rz(+pi/2))
#   - Position at home:
#       y = L2 + L4
#       z = L1 + L3
#       x = 0
#
R = np.array([[0, -1, 0],
              [1,  0, 0],
              [0,  0, 1]], dtype=float)   # Rz(+pi/2)

p = np.array([0, L2 + L4, L1 + L3], dtype=float)

M = np.eye(4)
M[:3, :3] = R
M[:3, 3] = p

print("=" * 60)
print("  Home Configuration M (all joints at zero)")
print("=" * 60)
print(f"M =\n{M}\n")


# =============================================================================
# Step 2: Screw Axes in the Space Frame {s}
# =============================================================================
# Joint 1: Screw about z at origin, pitch h
S1 = mr.ScrewToAxis(np.array([0, 0, 0]), np.array([0, 0, 1]), h)

# Joint 2: Revolute about y at top of L1
S2 = mr.ScrewToAxis(np.array([0, 0, L1]), np.array([0, 1, 0]), 0)

# Joint 3: Revolute about x at elbow (end of L2)
S3 = mr.ScrewToAxis(np.array([0, L2, L1]), np.array([1, 0, 0]), 0)

# Stack as columns (6 × n matrix)
Slist = np.column_stack([S1, S2, S3])

print("=" * 60)
print("  Screw Axes in Space Frame {s}")
print("=" * 60)
print(f"S1 = {S1}")
print(f"S2 = {S2}")
print(f"S3 = {S3}")
print()


# =============================================================================
# Step 3: Compute Joint Angles at Time t
# =============================================================================
theta1 = omega1 * t
theta2 = omega2 * t
theta3 = omega3 * t

thetalist = np.array([theta1, theta2, theta3])

print("=" * 60)
print(f"  Joint Angles at t = {t} s")
print("=" * 60)
print(f"θ1 = {theta1:.4f} rad  ({np.degrees(theta1):.1f}°)")
print(f"θ2 = {theta2:.4f} rad  ({np.degrees(theta2):.1f}°)")
print(f"θ3 = {theta3:.4f} rad  ({np.degrees(theta3):.1f}°)")
print()


# =============================================================================
# Step 4: Forward Kinematics — Space Frame (FKinSpace)
# =============================================================================
Ts = mr.FKinSpace(M, Slist, thetalist)

print("=" * 60)
print("  FKinSpace Result")
print("=" * 60)
print(f"Ts =\n{Ts}\n")


# =============================================================================
# Step 5: Compare with PA1 Result
# =============================================================================
Ts_pa1 = np.array([[0, 0, 1,              5],
                   [1, 0, 0,             -2],
                   [0, 1, 0, 10 + 2 * np.pi],
                   [0, 0, 0,              1]])

print("=" * 60)
print("  Comparison with PA1")
print("=" * 60)
print(f"Ts (PA1) =\n{Ts_pa1}")
print(f"\nTs - Ts_pa1 =\n{Ts - Ts_pa1}")
print(f"Match? {np.allclose(Ts, Ts_pa1)}\n")


# =============================================================================
# Step 6: Screw Axes in the Body Frame {b}
# =============================================================================
Minv = mr.TransInv(M)
AdMinv = mr.Adjoint(Minv)

B1 = AdMinv @ S1
B2 = AdMinv @ S2
B3 = AdMinv @ S3

Blist = np.column_stack([B1, B2, B3])

print("=" * 60)
print("  Screw Axes in Body Frame {b}")
print("=" * 60)
print(f"B1 = {B1}")
print(f"B2 = {B2}")
print(f"B3 = {B3}")
print()


# =============================================================================
# Step 7: Forward Kinematics — Body Frame (FKinBody)
# =============================================================================
Tb = mr.FKinBody(M, Blist, thetalist)

print("=" * 60)
print("  FKinBody Result")
print("=" * 60)
print(f"Tb =\n{Tb}\n")


# =============================================================================
# Step 8: Compare FKinSpace vs FKinBody
# =============================================================================
print("=" * 60)
print("  FKinSpace vs FKinBody")
print("=" * 60)
print(f"Ts - Tb =\n{Ts - Tb}")
print(f"Match? {np.allclose(Ts, Tb)}")

