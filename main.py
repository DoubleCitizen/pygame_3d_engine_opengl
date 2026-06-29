import pygame
import numpy as np
import my_math
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from objects.cube import Cube
from objects.camera import Camera
from objects.player import Player
from objects.surface import Surface
from objects.tesseract import Tesseract
from pygame_ext.renderer_3d import Renderer3D


SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
FOCAL = 400

cube1 = Cube(np.array([255, 255, 0]), np.array([-20, 0, 20], dtype=float), 10)
cube2 = Cube(np.array([255, 0, 255]), np.array([20, 0, 20], dtype=float), 10)
cube3 = Cube(np.array([35, 40, 255]), np.array([0, 0, 20], dtype=float), 10)
cube_light = Cube(np.array([255, 255, 255]), np.array([0, 0, 20], dtype=float), 1)
surface = Surface(np.array([35, 40, 80]), np.array([0, -5, -20], dtype=float), 50, 2)
tesseract = Tesseract(np.array([20, 255, 30]), np.array([0, 0, 120, 0], dtype=float), 5)

objects: list = [cube1, cube2, cube3, surface, tesseract, cube_light]

def main():
    pygame.init()
    pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("PyOpenGL Hello Triangle")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    clock = pygame.time.Clock()

    renderer_3d = Renderer3D(SCREEN_WIDTH, SCREEN_HEIGHT, cube_light)
    camera = Camera(pos=np.array([0.0, 0.0, 0.0], dtype=float), focal_length=400.0)
    player = Player(pos=np.array([0.0, 15.0, 0.0], dtype=float), camera=camera, objects=objects)

    # glMatrixMode(GL_PROJECTION)
    # glLoadIdentity()
    # glOrtho(0, SCREEN_WIDTH, SCREEN_HEIGHT, 0, -1, 1)
    # glMatrixMode(GL_MODELVIEW)
    # glLoadIdentity()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.MOUSEWHEEL:
                camera.focal_length += event.y * 20
                if camera.focal_length < 0:
                    camera.focal_length = 0

        # Получаем состояние клавиш и мыши
        keys = pygame.key.get_pressed()
        mouse_dx, mouse_dy = pygame.mouse.get_rel()

        # Передаем всё это камере — пускай сама разбирается!
        player.handle_input(keys, mouse_dx, mouse_dy)
        player.update()

        # glClearColor(0.1, 0.1, 0.1, 1.0)
        # glClear(GL_COLOR_BUFFER_BIT)
        cube1.rotate_in(my_math.grad2rad(1))
        cube2.rotate_in(0, my_math.grad2rad(1)) 
        cube3.rotate_in(0, 0, my_math.grad2rad(1))
        tesseract.rotate_in(hyper_yaw=0.01, hyper_roll=0.005)
        # for object in objects:
            # renderer_3d.add_queue_render_task(object, FOCAL, camera.pos, camera.yaw, camera.pitch)
        renderer_3d.draw_frame(objects, camera)
        # renderer_3d.draw_objects()

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

main()
