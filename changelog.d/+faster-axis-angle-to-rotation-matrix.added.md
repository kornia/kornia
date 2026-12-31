`axis_angle_to_rotation_matrix` now runs fewer tensor operations, which makes `rotate3d` and `RandomRotation3D` faster on CUDA.
