"""
Modern Robotics Library — Function Demonstrations
===================================================
ME 5463 – Programming Assignment 2

This script demonstrates the usage of key functions from the
`modern_robotics` Python package (pip install modern_robotics).

Reference:  Lynch & Park, "Modern Robotics: Mechanics, Planning,
            and Control", Cambridge University Press, 2017.

Functions demonstrated:
    so(3) helpers  : VecToso3, so3ToVec, MatrixExp3, MatrixLog3, AxisAng3
    SO(3) helpers  : RotInv
    se(3) helpers  : VecTose3, se3ToVec, MatrixExp6, MatrixLog6, AxisAng6
    SE(3) helpers  : RpToTrans, TransToRp, TransInv, ScrewToAxis, Adjoint
    Forward Kin.   : FKinSpace, FKinBody
"""

import numpy as np
import modern_robotics as mr

np.set_printoptions(precision=4, suppress=True)

# ═══════════════════════════════════════════════════════════════════
# Helper to print section banners
# ═══════════════════════════════════════════════════════════════════
def banner(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ═══════════════════════════════════════════════════════════════════
#  1.  VecToso3  —  ℝ³ → so(3)   (vector → 3×3 skew-symmetric)
# ═══════════════════════════════════════════════════════════════════
banner("1. VecToso3")

omg = np.array([1, 2, 3])
so3mat = mr.VecToso3(omg)

print(f"Input  ω        = {omg}")
print(f"Output [ω]      =\n{so3mat}")
print("(Skew-symmetric: [ω] maps v ↦ ω × v)")


# ═══════════════════════════════════════════════════════════════════
#  2.  so3ToVec  —  so(3) → ℝ³   (skew-symmetric → vector)
# ═══════════════════════════════════════════════════════════════════
banner("2. so3ToVec")

omg_recovered = mr.so3ToVec(so3mat)

print(f"Input  [ω]      =\n{so3mat}")
print(f"Output  ω       = {omg_recovered}")
print(f"Match original? {np.allclose(omg, omg_recovered)}")


# ═══════════════════════════════════════════════════════════════════
#  3.  AxisAng3  —  ω̂θ → (ω̂, θ)
# ═══════════════════════════════════════════════════════════════════
banner("3. AxisAng3")

expc3 = np.array([1, 2, 3])           # exponential coordinates ω̂θ
omghat, theta = mr.AxisAng3(expc3)

print(f"Input  ω̂θ      = {expc3}")
print(f"Axis   ω̂       = {omghat}")
print(f"Angle  θ        = {theta:.4f} rad  ({np.degrees(theta):.2f}°)")
print(f"‖ω̂‖            = {np.linalg.norm(omghat):.4f}  (should be 1)")


# ═══════════════════════════════════════════════════════════════════
#  4.  MatrixExp3  —  [ω̂θ] ∈ so(3) → R ∈ SO(3)   (Rodrigues)
# ═══════════════════════════════════════════════════════════════════
banner("4. MatrixExp3")

# Rotate π/2 about the z-axis
theta_z = np.pi / 2
so3mat_z = mr.VecToso3(np.array([0, 0, 1]) * theta_z)
R = mr.MatrixExp3(so3mat_z)

print(f"Rotation of π/2 about z-axis:")
print(f"[ω̂θ] =\n{so3mat_z}")
print(f"R     =\n{R}")
print(f"det(R) = {np.linalg.det(R):.4f}  (should be 1)")


# ═══════════════════════════════════════════════════════════════════
#  5.  MatrixLog3  —  R ∈ SO(3) → [ω̂θ] ∈ so(3)
# ═══════════════════════════════════════════════════════════════════
banner("5. MatrixLog3")

so3mat_log = mr.MatrixLog3(R)

print(f"Input  R        =\n{R}")
print(f"Output [ω̂θ]    =\n{so3mat_log}")
print(f"Matches original [ω̂θ]? {np.allclose(so3mat_z, so3mat_log)}")


# ═══════════════════════════════════════════════════════════════════
#  6.  RotInv  —  R⁻¹ = Rᵀ   (inverse of a rotation matrix)
# ═══════════════════════════════════════════════════════════════════
banner("6. RotInv")

Rinv = mr.RotInv(R)

print(f"R     =\n{R}")
print(f"R⁻¹   =\n{Rinv}")
print(f"R · R⁻¹ =\n{R @ Rinv}")
print(f"Is identity? {np.allclose(R @ Rinv, np.eye(3))}")


# ═══════════════════════════════════════════════════════════════════
#  7.  VecTose3  —  ℝ⁶ → se(3)   (twist vector → 4×4 matrix)
# ═══════════════════════════════════════════════════════════════════
banner("7. VecTose3")

V = np.array([1, 2, 3, 4, 5, 6])     # twist: [ω; v]
se3mat = mr.VecTose3(V)

print(f"Input  𝒱       = {V}")
print(f"Output [𝒱]     =\n{se3mat}")


# ═══════════════════════════════════════════════════════════════════
#  8.  se3ToVec  —  se(3) → ℝ⁶   (4×4 matrix → twist vector)
# ═══════════════════════════════════════════════════════════════════
banner("8. se3ToVec")

V_recovered = mr.se3ToVec(se3mat)

print(f"Input  [𝒱]     =\n{se3mat}")
print(f"Output  𝒱      = {V_recovered}")
print(f"Match original? {np.allclose(V, V_recovered)}")


# ═══════════════════════════════════════════════════════════════════
#  9.  AxisAng6  —  𝒮θ → (𝒮, θ)
# ═══════════════════════════════════════════════════════════════════
banner("9. AxisAng6")

expc6 = np.array([1, 0, 0, 0, 2, 3])  # exponential coordinates 𝒮θ
S, theta6 = mr.AxisAng6(expc6)

print(f"Input  𝒮θ      = {expc6}")
print(f"Screw  𝒮       = {S}")
print(f"Angle  θ        = {theta6:.4f} rad")


# ═══════════════════════════════════════════════════════════════════
# 10.  MatrixExp6  —  [𝒮θ] ∈ se(3) → T ∈ SE(3)
# ═══════════════════════════════════════════════════════════════════
banner("10. MatrixExp6")

# Rotate π/6 about z and translate along z
se3input = mr.VecTose3(np.array([0, 0, 1, 0, 0, 0.5]) * (np.pi / 6))
T = mr.MatrixExp6(se3input)

print(f"[𝒮θ] =\n{se3input}")
print(f"T    =\n{T}")


# ═══════════════════════════════════════════════════════════════════
# 11.  MatrixLog6  —  T ∈ SE(3) → [𝒮θ] ∈ se(3)
# ═══════════════════════════════════════════════════════════════════
banner("11. MatrixLog6")

se3log = mr.MatrixLog6(T)

print(f"Input  T        =\n{T}")
print(f"Output [𝒮θ]    =\n{se3log}")
print(f"Matches original? {np.allclose(se3input, se3log)}")


# ═══════════════════════════════════════════════════════════════════
# 12.  RpToTrans  —  (R, p) → T   (rotation + position → SE(3))
# ═══════════════════════════════════════════════════════════════════
banner("12. RpToTrans")

R12 = np.array([[1, 0,  0],
                [0, 0, -1],
                [0, 1,  0]])          # 90° about x
p12 = np.array([1, 2, 5])

T12 = mr.RpToTrans(R12, p12)

print(f"R =\n{R12}")
print(f"p = {p12}")
print(f"T =\n{T12}")


# ═══════════════════════════════════════════════════════════════════
# 13.  TransToRp  —  T → (R, p)   (SE(3) → rotation + position)
# ═══════════════════════════════════════════════════════════════════
banner("13. TransToRp")

R_out, p_out = mr.TransToRp(T12)

print(f"Input T =\n{T12}")
print(f"R =\n{R_out}")
print(f"p = {p_out}")
print(f"Matches? R: {np.allclose(R12, R_out)}, p: {np.allclose(p12, p_out)}")


# ═══════════════════════════════════════════════════════════════════
# 14.  TransInv  —  T⁻¹   (inverse of a homogeneous transform)
# ═══════════════════════════════════════════════════════════════════
banner("14. TransInv")

Tinv = mr.TransInv(T12)

print(f"T     =\n{T12}")
print(f"T⁻¹   =\n{Tinv}")
print(f"T · T⁻¹ =\n{T12 @ Tinv}")
print(f"Is identity? {np.allclose(T12 @ Tinv, np.eye(4))}")


# ═══════════════════════════════════════════════════════════════════
# 15.  ScrewToAxis  —  (q, ŝ, h) → 𝒮  (screw axis representation)
# ═══════════════════════════════════════════════════════════════════
banner("15. ScrewToAxis")

q = np.array([3, 0, 0])              # point on the screw axis
s_hat = np.array([0, 0, 1])          # unit direction of axis
h = 2                                 # pitch (linear/angular)
S_axis = mr.ScrewToAxis(q, s_hat, h)

print(f"Point on axis  q  = {q}")
print(f"Axis direction ŝ  = {s_hat}")
print(f"Pitch          h  = {h}")
print(f"Screw axis     𝒮  = {S_axis}")
print("  (𝒮 = [ŝ; -ŝ×q + hŝ] = [ω; v])")


# ═══════════════════════════════════════════════════════════════════
# 16.  Adjoint  —  [Ad_T]  (6×6 adjoint representation of T)
# ═══════════════════════════════════════════════════════════════════
banner("16. Adjoint")

T16 = np.array([[1, 0,  0, 0],
                [0, 0, -1, 0],
                [0, 1,  0, 3],
                [0, 0,  0, 1]])

AdT = mr.Adjoint(T16)

print(f"T =\n{T16}")
print(f"[Ad_T] (6×6) =\n{AdT}")
print(f"Shape: {AdT.shape}")
print("\n[Ad_T] transforms twists between frames:")
print("  𝒱_s = [Ad_Tsb] · 𝒱_b")


# ═══════════════════════════════════════════════════════════════════
# 17.  FKinSpace  —  Forward Kinematics (Space Frame)
# ═══════════════════════════════════════════════════════════════════
banner("17. FKinSpace — 3R Planar Robot (Space Frame)")

# Example: 3-link planar robot, each link length = 1
#   Joint axes all along z, at the base of each link.
L1, L2, L3 = 1.0, 1.0, 1.0

M = np.array([[1, 0, 0, L1 + L2 + L3],
              [0, 1, 0,             0],
              [0, 0, 1,             0],
              [0, 0, 0,             1]])  # home config (all θ = 0)

# Screw axes in the SPACE frame at the home configuration
S1 = np.array([0, 0, 1,  0, 0,            0])     # revolute at origin
S2 = np.array([0, 0, 1,  0, -L1,          0])     # revolute at (L1, 0)
S3 = np.array([0, 0, 1,  0, -(L1 + L2),   0])     # revolute at (L1+L2, 0)
Slist = np.array([S1, S2, S3]).T                    # 6×n matrix

thetalist = np.array([np.pi / 4, -np.pi / 4, np.pi / 2])

T_space = mr.FKinSpace(M, Slist, thetalist)

print(f"Home configuration M =\n{M}")
print(f"Joint angles θ = {np.degrees(thetalist)} deg")
print(f"\nEnd-effector pose (space frame):")
print(f"T =\n{T_space}")


# ═══════════════════════════════════════════════════════════════════
# 18.  FKinBody  —  Forward Kinematics (Body Frame)
# ═══════════════════════════════════════════════════════════════════
banner("18. FKinBody — 3R Planar Robot (Body Frame)")

# Screw axes in the BODY frame at the home configuration
B1 = np.array([0, 0, 1,  0, (L1 + L2 + L3), 0])   # revolute, body frame
B2 = np.array([0, 0, 1,  0, (L2 + L3),      0])
B3 = np.array([0, 0, 1,  0, L3,             0])
Blist = np.array([B1, B2, B3]).T                     # 6×n matrix

T_body = mr.FKinBody(M, Blist, thetalist)

print(f"Body-frame screw axes Blist =\n{Blist}")
print(f"Joint angles θ = {np.degrees(thetalist)} deg")
print(f"\nEnd-effector pose (body frame):")
print(f"T =\n{T_body}")
print(f"\nFKinSpace == FKinBody? {np.allclose(T_space, T_body)}")


# ═══════════════════════════════════════════════════════════════════
#  Summary
# ═══════════════════════════════════════════════════════════════════
banner("Summary")
print("""
All 18 functions demonstrated successfully:

  so(3) / SO(3):
      VecToso3, so3ToVec, MatrixExp3, MatrixLog3, AxisAng3, RotInv

  se(3) / SE(3):
      VecTose3, se3ToVec, MatrixExp6, MatrixLog6, AxisAng6,
      RpToTrans, TransToRp, TransInv, ScrewToAxis, Adjoint

  Forward Kinematics:
      FKinSpace, FKinBody
""")
