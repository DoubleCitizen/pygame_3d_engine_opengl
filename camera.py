import numpy as np

def project_3d_to_2d_linear(XYZ: np.ndarray, focal_length, screen_width, screen_height, camera_pos: np.ndarray, angle_yaw: float = 0, angle_pitch: float = 0, angle_roll: float = 0) -> tuple[None | np.ndarray, None | np.ndarray, bool]:
    
    # 1. Вычитаем позицию камеры (делаем камеру центром мира)
    relative_XYZ = XYZ - camera_pos
    X, Y, Z = relative_XYZ

    # 2. Поворачиваем мир в противоположную сторону от взгляда мыши
    yaw = -angle_yaw
    pitch = -angle_pitch
    roll = angle_roll

    # Вращение влево-вправо
    X_new = X * np.cos(yaw) - Z * np.sin(yaw)
    Z_new = X * np.sin(yaw) + Z * np.cos(yaw)
    X, Z = X_new, Z_new

    # Вращение вверх-вниз
    Y_new = Y * np.cos(pitch) - Z * np.sin(pitch)
    Z_new = Y * np.sin(pitch) + Z * np.cos(pitch)
    Y, Z = Y_new, Z_new

    # # Вращение в бока влево-вправо (сверхну-вниз)
    Y_new = Y * np.cos(roll) - X * np.sin(roll)
    X_new = Y * np.sin(roll) + X * np.cos(roll)
    Y, X = Y_new, X_new

    if Z <= 0:
        Z = 0.00000001
        return None, np.array([X, Y, Z], dtype=float), False

    x_proj: float = (X * focal_length) / Z
    y_proj: float = (Y * focal_length) / Z

    screen_x = screen_width / 2 + x_proj
    screen_y = screen_height / 2 - y_proj

    is_visible = (0 <= screen_x <= screen_width) and (0 <= screen_y <= screen_height)
    
    return np.array([screen_x, screen_y], dtype=float), np.array([X, Y, Z], dtype=float), is_visible

def world_to_camera(XYZ: np.ndarray, camera_pos: np.ndarray, angle_yaw: float = 0, angle_pitch: float = 0) -> np.ndarray:
    X, Y, Z = XYZ - camera_pos
    yaw = -angle_yaw
    pitch = -angle_pitch

    X_new = X * np.cos(yaw) - Z * np.sin(yaw)
    Z_new = X * np.sin(yaw) + Z * np.cos(yaw)
    X, Z = X_new, Z_new

    Y_new = Y * np.cos(pitch) - Z * np.sin(pitch)
    Z_new = Y * np.sin(pitch) + Z * np.cos(pitch)
    Y, Z = Y_new, Z_new

    return np.array([X, Y, Z], dtype=float)


def camera_to_screen(cam_xyz: np.ndarray, focal: float, screen_width: float = 800, screen_height: float = 600) -> tuple:
    x = screen_width  / 2 + (cam_xyz[0] * focal) / cam_xyz[2]
    y = screen_height / 2 - (cam_xyz[1] * focal) / cam_xyz[2]
    return (x, y)


def project_4d_to_3d(XYZW: np.ndarray, focal_length_4d, D=3.0):
    X, Y, Z, W = XYZW
    
    # Сжимаем 4D в 3D за счет гипер-перспективы W
    X_3d = (X * focal_length_4d) / (W + D)
    Y_3d = (Y * focal_length_4d) / (W + D)
    Z_3d = (Z * focal_length_4d) / (W + D)
    
    return np.array([X_3d, Y_3d, Z_3d], dtype=float)

def project_3d_to_2d_matrix(XYZ: np.ndarray, focal_length, screen_width, screen_height, camera_pos: np.ndarray, angle_yaw: float = 0, angle_pitch: float = 0) -> tuple[None | np.ndarray, None | np.ndarray, bool]:
    # 1. Вычитаем позицию камеры (делаем камеру центром мира)
    relative_XYZ = XYZ - camera_pos
    X, Y, Z = relative_XYZ
    cx, cy, cz = camera_pos
    
    T = np.array([
        [1, 0, 0, -cx],
        [0, 1, 0, -cy],
        [0, 0, 1, -cz],
        [0, 0, 0, 1]
    ], dtype=float)

    R_yaw = np.array([
        [np.cos(angle_yaw), 0, np.sin(angle_yaw),     0],
        [0,                 1, 0,                       1],
        [-np.sin(angle_yaw),0, np.cos(angle_yaw),     0],
        [0                  ,0, 0,                      1]
    ], dtype=float)

    R_pitch = np.array([
        [1, 0,                    0,                     0],
        [0, np.cos(-angle_pitch), -np.sin(-angle_pitch), 0],
        [0, np.sin(-angle_pitch), np.cos(-angle_pitch),  0],
        [0, 0,                    0,                     1]
    ], dtype=float)

    f = focal_length
    P = np.array([
        [f, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 1, 0]
    ], dtype=float)

    VP = P @ R_pitch @ R_yaw @ T

    # Превращаем входную точку [X, Y, Z] в 4D-вектор [X, Y, Z, 1]
    point_4d = np.array([XYZ[0], XYZ[1], XYZ[2], 1.0], dtype=float)

    # Умножаем матрицу на точку
    projected_4d = VP @ point_4d

    # Извлекаем получившиеся компоненты
    X_clip, Y_clip, Z_clip, W_clip = projected_4d

    # Отсекаем всё, что за спиной (глубина W_clip, которая равна Z, должна быть больше нуля)
    if W_clip <= 0:
        return None, point_4d[:2], False

    # ПЕРСПЕКТИВНОЕ ДЕЛЕНИЕ (Делим X и Y на W_clip, то есть на глубину Z)
    x_proj = X_clip / W_clip
    y_proj = Y_clip / W_clip

    # Перенос в систему координат экрана
    screen_x = screen_width / 2 + x_proj
    screen_y = screen_height / 2 - y_proj

    is_visible = (0 <= screen_x <= screen_width) and (0 <= screen_y <= screen_height)

    return np.array([screen_x, screen_y], dtype=float), point_4d[:2], is_visible

WIDTH = 800
HEIGHT = 600
FOCAL = 400

# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([0, 0, 15], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([10, 0, 15], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([0, 10, 15], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# point_coords, visible = project_3d_to_2d(np.array([10, 10, 15], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")


# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([5, 5, 20], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([15, 5, 20], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# # Точка прямо перед нами
# point_coords, visible = project_3d_to_2d(np.array([5, 15, 20], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")

# point_coords, visible = project_3d_to_2d(np.array([15, 15, 20], dtype=float), FOCAL, WIDTH, HEIGHT)
# print(f"Пиксели: {point_coords}, Видна на экране: {visible}")
