import time

import pygame
import numpy as np
import my_math
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from objects.base_objects import BaseObjects3D
from camera import world_to_camera, camera_to_screen
from objects.surface import Surface

NEAR = 0.1


def _clip_polygon(verts: list[np.ndarray]) -> list[np.ndarray]:
    result = []
    n = len(verts)
    for i in range(n):
        A = verts[i]
        B = verts[(i + 1) % n]
        a_inside = A[2] >= NEAR
        b_inside = B[2] >= NEAR

        if a_inside:
            result.append(A)

        if a_inside != b_inside:
            t = (NEAR - A[2]) / (B[2] - A[2])
            P = A + t * (B - A)
            result.append(P)

    return result


def _clip_line(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    a_inside = A[2] >= NEAR
    b_inside = B[2] >= NEAR

    if not a_inside and not b_inside:
        return None, None

    if a_inside and b_inside:
        return A, B

    t = (NEAR - A[2]) / (B[2] - A[2])
    P = A + t * (B - A)
    return (A, P) if a_inside else (P, B)


class Renderer3D:
    def __init__(self, screen_width, screen_height, cube_light):
        self.width = screen_width
        self.height = screen_height
        self.cube_light = cube_light

        # Читаем исходный код шейдеров из файлов и компилируем их на GPU.
        # compileShader — компилирует один шейдер, compileProgram — линкует оба в одну программу.
        # Вызывать только после pygame.display.set_mode(..., OPENGL) — нужен активный OpenGL-контекст.
        with open('shaders/main.vert', 'r', encoding='utf-8') as f:
            vertex_shader_source = f.read()
        with open('shaders/main.frag', 'r', encoding='utf-8') as f:
            fragment_shader_source = f.read()
        self._texture_grass = pygame.image.load('textures/grass-1.jpg')
        image_data = pygame.image.tostring(self._texture_grass, "RGB")
        width = self._texture_grass.get_width()
        height = self._texture_grass.get_height()

        self.shader = compileProgram(
            compileShader(vertex_shader_source, GL_VERTEX_SHADER),
            compileShader(fragment_shader_source, GL_FRAGMENT_SHADER)
        )

        # Z-буфер (буфер глубины) — GPU запоминает глубину каждого нарисованного пикселя.
        # Если следующий пиксель дальше от камеры — он не перекрывает уже нарисованный.
        # Без этого дальние грани рисовались бы поверх ближних.
        glEnable(GL_DEPTH_TEST)

        # Запрашиваем у OpenGL числовые ID uniform-переменных в скомпилированном шейдере.
        # Эти ID нужны чтобы потом передавать значения матриц через glUniformMatrix4fv.
        # "viewMatrix" и "projectionMatrix" — имена переменных в main.vert.
        
        self.light_dir_location = glGetUniformLocation(self.shader, "lightDir")
        self.view_matrix_location = glGetUniformLocation(self.shader, "viewMatrix")
        self.projection_matrix_location = glGetUniformLocation(self.shader, "projectionMatrix")
        self.texture_location = glGetUniformLocation(self.shader, "texture0")
        self.useTexture = glGetUniformLocation(self.shader, "useTexture")
        self.texture_grass_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_grass_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, image_data)
        glUseProgram(self.shader)
        glUniform1i(self.texture_location, 0)
        glUseProgram(0)

    def _create_projection_matrix(self, focal_length):
        # Матрица перспективной проекции: переводит 3D-координаты в 2D экранные.
        # Чем больше Z (дальше от камеры) — тем меньше объект на экране.
        # f — нормализованное фокусное расстояние относительно ширины экрана.
        f = focal_length / (self.width / 2)
        aspect = self.width / self.height
        z_near = 0.1    # ближняя плоскость отсечения — ближе не рисуем
        z_far = 1000.0  # дальняя плоскость отсечения — дальше не рисуем

        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / aspect  # масштаб по X с учётом соотношения сторон
        proj[1, 1] = f           # масштаб по Y
        proj[2, 2] = -(z_far + z_near) / (z_far - z_near)       # глубина в NDC [-1, 1]
        proj[2, 3] = -1.0        # перспективное деление: W = -Z (чем дальше, тем меньше)
        proj[3, 2] = -(2.0 * z_far * z_near) / (z_far - z_near) # линеаризация глубины
        return proj

    def _create_view_matrix(self, camera):
        # Матрица вида: переводит мировые координаты в пространство камеры.
        # Идея: вместо того чтобы двигать камеру, двигаем весь мир в обратную сторону.

        # Матрица переноса T: смещаем мир так, чтобы камера оказалась в начале координат.
        T = np.identity(4, dtype=np.float32)
        T[3, 0] = -camera.pos[0]
        T[3, 1] = -camera.pos[1]
        T[3, 2] = -camera.pos[2]

        # Матрица вращения по Yaw (поворот головой влево-вправо, ось Y).
        # Минус — потому что крутим мир в обратную сторону от поворота камеры.
        yaw = -camera.yaw
        R_yaw = np.identity(4, dtype=np.float32)
        R_yaw[0, 0] = np.cos(yaw);  R_yaw[0, 2] = -np.sin(yaw)
        R_yaw[2, 0] = np.sin(yaw);  R_yaw[2, 2] = np.cos(yaw)

        # Матрица вращения по Pitch (наклон головы вверх-вниз, ось X).
        pitch = -camera.pitch
        R_pitch = np.identity(4, dtype=np.float32)
        R_pitch[1, 1] = np.cos(pitch);  R_pitch[1, 2] = np.sin(pitch)
        R_pitch[2, 1] = -np.sin(pitch); R_pitch[2, 2] = np.cos(pitch)

        # Порядок важен: сначала переносим в начало координат, потом вращаем.
        view = T @ R_yaw @ R_pitch
        return view

    def _light(self, obj: BaseObjects3D, normal):
        light_dir = np.array([0, 20, 0])
        light_dir = light_dir / np.linalg.norm(light_dir) 
        ambient = 0.7  # минимум 20% яркости всегда
        intensity = max(0, np.dot(normal, light_dir))
        color = np.clip(obj.get_color() * (ambient + intensity * (1 - ambient)), 0, 255)
        return color

    def draw_frame(self, objects: BaseObjects3D, camera):
        # Устанавливаем цвет фона (R, G, B, A) и очищаем цветовой буфер и Z-буфер глубины.
        # Без очистки Z-буфера артефакты глубины накапливаются между кадрами.
        glClearColor(0.1, 0.1, 0.1, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Говорим OpenGL использовать наши скомпилированные шейдеры для всех последующих draw-вызовов.
        glUseProgram(self.shader)
        glUniform1i(self.texture_location, 0)

        # Считаем матрицы на CPU и копируем их в uniform-переменные шейдера на GPU.
        # Эти матрицы одинаковы для всех вершин в кадре — меняется только позиция/поворот камеры.
        proj_mat = self._create_projection_matrix(camera.focal_length)
        view_mat = self._create_view_matrix(camera)
        t = time.time()
        
        light_dir = np.array([np.sin(t), np.cos(t * 0.5), np.cos(t)], dtype=np.float32)
        self.cube_light.set_pos(np.array(light_dir * 20, dtype=np.float32))
        light_dir = light_dir / np.linalg.norm(light_dir)
        glUniform3fv(self.light_dir_location, 1, light_dir)

        glUniformMatrix4fv(self.projection_matrix_location, 1, GL_FALSE, proj_mat)
        glUniformMatrix4fv(self.view_matrix_location, 1, GL_FALSE, view_mat)
        # glUniform3fv(self.light_dir_location, 1, light_dir)

        # Собираем все вершины всех объектов в один плоский список.
        # Каждая вершина = 6 чисел: [x, y, z, r, g, b]
        # Полигоны с 4+ вершинами разбиваем на треугольники веерным методом: (0,1,2), (0,2,3), ...
        # GPU умеет рисовать только треугольники — это базовый примитив.
        all_vertices = []
        for obj in objects:
            verts = obj.get_vertices()
            faces = obj.get_faces()
            color = np.clip(obj.get_color() / 255.0, 0.0, 1.0)
            if isinstance(obj, Surface):
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.texture_grass_id)
                glUniform1i(self.useTexture, 1)
            else:
                glUniform1i(self.useTexture, 0)

            if faces:
                for i, face in enumerate(faces):
                    normal = obj.get_facets_normals()[i] / np.linalg.norm(obj.get_facets_normals()[i])
                    uv = obj.get_face_uvs()[i]
                    for j in range(1, len(face) - 1):
                        all_vertices.extend(verts[face[0]]);     all_vertices.extend(color); all_vertices.extend(normal); all_vertices.extend(uv[0])
                        all_vertices.extend(verts[face[j]]);     all_vertices.extend(color); all_vertices.extend(normal); all_vertices.extend(uv[j])
                        all_vertices.extend(verts[face[j + 1]]); all_vertices.extend(color); all_vertices.extend(normal); all_vertices.extend(uv[j + 1])

        if not all_vertices:
            glUseProgram(0)  # отключаем шейдер перед выходом — нечего рисовать
            return

        vertex_data = np.array(all_vertices, dtype=np.float32)

        # VAO (Vertex Array Object) запоминает всю конфигурацию атрибутов ниже —
        # какие VBO подключены и как читать из них данные.
        # Достаточно сделать glBindVertexArray перед рисованием вместо повторной настройки.
        vao = glGenVertexArrays(1)
        glBindVertexArray(vao)

        # VBO (Vertex Buffer Object) — буфер в памяти GPU.
        # Копируем туда наш numpy-массив из RAM.
        # GL_DYNAMIC_DRAW — подсказка GPU что данные будут меняться каждый кадр (оптимизация размещения).
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertex_data.nbytes, vertex_data, GL_DYNAMIC_DRAW)

        # Stride — шаг в байтах от начала одной вершины до начала следующей.
        # 6 чисел × 4 байта (float32) = 24 байта.
        # stride = 6 * 4
        # stride = 9 * 4
        stride = 11 * 4

        # glEnableVertexAttribArray(0) — включаем слот 0 (по умолчанию все слоты выключены).
        # glVertexAttribPointer(
        #   0,               — номер слота (совпадает с layout location=0 в main.vert)
        #   3,               — сколько чисел на одну вершину (x, y, z — три числа)
        #   GL_FLOAT,        — тип каждого числа (32-битный float)
        #   GL_FALSE,        — не нормализовать (не сжимать значения в диапазон 0..1)
        #   stride,          — шаг в байтах до следующей вершины (24 байта)
        #   ctypes.c_void_p(0) — смещение в байтах от начала вершины до этого атрибута (0 = самое начало)
        # )
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))

        # Слот 1 — цвет RGB. Всё то же самое, но смещение 12 байт (XYZ занимают 3 × 4 = 12 байт).
        # glEnableVertexAttribArray(
        #   1,               — номер слота (совпадает с layout location=1 в main.vert)
        # )
        # glVertexAttribPointer(
        #   1,               — номер слота
        #   3,               — три числа на вершину (r, g, b)
        #   GL_FLOAT,        — тип float
        #   GL_FALSE,        — не нормализовать
        #   stride,          — шаг 24 байта
        #   ctypes.c_void_p(12) — смещение 12 байт (пропускаем XYZ)
        # )
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))

        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(24))

        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(36))

        # Отправляем команду GPU нарисовать треугольники.
        # vertex_count — сколько вершин всего (каждые 3 образуют один треугольник).
        vertex_count = len(vertex_data) // 11
        glDrawArrays(GL_TRIANGLES, 0, vertex_count)

        # Отвязываем буферы и удаляем их с GPU — данные пересобираются каждый кадр.
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)
        glDeleteBuffers(1, [vbo])
        glDeleteVertexArrays(1, [vao])

        # Отключаем шейдерную программу. 0 в OpenGL всегда означает "ничего".
        glUseProgram(0)
    # def __init__(self, screen_width, screen_height):
    #     self._screen_width, self._screen_height = screen_width, screen_height
    #     self._queue_render_task: list = []

    # def add_queue_render_task(self, obj: BaseObjects3D, focal_lenght, camera_pos, angle_yaw, angle_pitch):
    #     self._queue_render_task.append((obj, focal_lenght, camera_pos, angle_yaw, angle_pitch))

    # def draw_objects(self):
    #     light_dir = np.array([0, 20, 0])
    #     light_dir = light_dir / np.linalg.norm(light_dir) 

    #     distances_and_id: list[list] = []
    #     for i, render_task in enumerate(self._queue_render_task):
    #         obj, _, camera_pos, angle_yaw, angle_pitch = render_task
    #         distance = my_math.get_distance(obj.get_pos(), camera_pos)
    #         distances_and_id.append((i, distance))

    #     distances_and_id.sort(key=lambda x: x[1], reverse=True)

    #     for dist_id in distances_and_id:
    #         index, _ = dist_id
    #         obj, focal, camera_pos, angle_yaw, angle_pitch = self._queue_render_task[index]

    #         # Шаг 1: переводим все вершины из мирового пространства в пространство камеры
    #         cam_coords = [
    #             world_to_camera(v, camera_pos, angle_yaw, angle_pitch)
    #             for v in obj.get_vertices()
    #         ]

    #         faces = obj.get_faces()
    #         edges = obj.get_edges()

    #         if faces:
    #             for j, face in enumerate(faces):
    #                 # Шаг 2: собираем вершины грани в пространстве камеры
    #                 face_cam = [cam_coords[i] for i in face]

    #                 # Шаг 3: обрезаем грань по ближней плоскости
    #                 clipped = _clip_polygon(face_cam)
    #                 if len(clipped) < 3:
    #                     continue

    #                 # Шаг 4: проецируем обрезанные вершины на экран
    #                 screen_pts = [
    #                     camera_to_screen(c, focal)
    #                     for c in clipped
    #                 ]
    #                 normal = obj.get_facets_normals()[j] / np.linalg.norm(obj.get_facets_normals()[j])
    #                 # ambient = 0.7  # минимум 20% яркости всегда
    #                 # intensity = max(0, np.dot(normal, light_dir))
    #                 # color = np.clip(obj.get_color() * (ambient + intensity * (1 - ambient)), 0, 255)
    #                 color_norm = obj.get_color() / 255
    #                 glColor3fv(color_norm)
    #                 glBegin(GL_TRIANGLES)
    #                 for i in range(1, len(screen_pts) - 1):
    #                     glVertex2f(*screen_pts[0])
    #                     glVertex2f(*screen_pts[i])
    #                     glVertex2f(*screen_pts[i + 1])
    #                 glEnd()
    #                 # pygame.draw.polygon(screen, color, screen_pts)
    #         else:
    #             for edge in edges:
    #                 A, B = _clip_line(cam_coords[edge[0]], cam_coords[edge[1]])
    #                 if A is None:
    #                     continue
    #                 s0 = camera_to_screen(A, focal)
    #                 s1 = camera_to_screen(B, focal)
    #                 color_norm = obj.get_color() / 255
    #                 glBegin(GL_LINES)
    #                 glColor(color_norm)
    #                 glVertex(s0)
    #                 glColor(color_norm)
    #                 glVertex(s1)
    #                 glEnd()
    #                 # pygame.draw.line(screen, obj.get_color(), s0, s1, 2)

    #     self._queue_render_task = []
