#version 330 core
// Фрагментный шейдер запускается GPU для каждого пикселя треугольника отдельно и параллельно.
// Его задача — вычислить цвет этого пикселя.

// Принимаем цвет из вершинного шейдера.
// GPU автоматически интерполировал его между вершинами — пиксели внутри треугольника
// получают плавный переход цвета, а не цвет одной конкретной вершины.
in vec3 fragmentColor;
in vec3 fragmentNormal;

uniform vec3 lightDir;

// Итоговый цвет пикселя который запишется в буфер кадра (то что увидим на экране).
// vec4 = [r, g, b, a], где a — прозрачность (alpha).
out vec4 color;

void main() {
    // Берём RGB из вершинного шейдера и добавляем alpha = 1.0 (полностью непрозрачный).
    float ambient = 0.3;
    float diffuse = max(0.0, dot(fragmentNormal, lightDir));
    vec3 color3 = fragmentColor * (ambient + diffuse * (1.0 - ambient));
    color = vec4(color3, 1.0);
}
