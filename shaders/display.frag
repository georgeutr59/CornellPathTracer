#version 430 core

in vec2 textureCoordinate;
out vec4 fragmentColor;

// Это выходная текстура вычислительного шейдера. C++ привязывает её перед отрисовкой.
uniform sampler2D renderTexture;

void main()
{
    // Берём готовый RGB-цвет изображения по координатам, полученным от вершинного шейдера.
    fragmentColor = texture(renderTexture, textureCoordinate);
}
