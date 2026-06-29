#version 330 core
// Вершинный шейдер запускается GPU для каждой вершины отдельно и параллельно.
// Его единственная задача — вычислить где на экране окажется эта вершина.

// Входные данные из VBO (буфера на GPU).
// layout(location = N) — номер слота, совпадает с первым аргументом glVertexAttribPointer в Python.
layout(location = 0) in vec3 vertexPosition; // мировые координаты вершины [x, y, z]
layout(location = 1) in vec3 vertexColor;    // цвет вершины [r, g, b], значения 0.0–1.0
layout(location = 2) in vec3 vertexNormal;
layout(location = 3) in vec2 vertexUV;

// Uniform-переменные — одинаковы для всех вершин в кадре, задаются из Python через glUniformMatrix4fv.
uniform mat4 viewMatrix;        // переводит мировые координаты в пространство камеры
uniform mat4 projectionMatrix;  // добавляет перспективу (дальше = меньше)
uniform vec3 lightDir;

// out-переменная передаётся в фрагментный шейдер.
// GPU автоматически интерполирует её между вершинами треугольника.
out vec3 fragmentColor;
out vec3 fragmentNormal;
out vec2 uvCoords;

void main() {
    // Цепочка преобразований: мировые координаты → камера → экран.
    // vec4(vertexPosition, 1.0) — расширяем до 4D, четвёртая компонента 1.0 означает "точка" (не вектор).
    // gl_Position — встроенная переменная, куда ОБЯЗАТЕЛЬНО нужно записать итоговую позицию.
    gl_Position = projectionMatrix * viewMatrix * vec4(vertexPosition, 1.0);

    // Просто пробрасываем цвет в фрагментный шейдер без изменений.
    // float ambient = 0.3;
    // float diffuse = max(0.0, dot(vertexNormal, lightDir));
    // fragmentColor = vertexColor * (ambient + diffuse * (1.0 - ambient));
    fragmentNormal = vertexNormal;
    fragmentColor = vertexColor;
    uvCoords = vertexUV;
}
