#include <QtWidgets>
#include <QOpenGLFunctions_4_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLWidget>
#include <QSurfaceFormat>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <utility>

#ifdef Q_OS_WIN
extern "C" {
// Подсказка драйверу NVIDIA на ноутбуках с двумя GPU. Фактический рендерер позже узнаём через GL_RENDERER.
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

namespace {

// Начальное разрешение расчёта. Размер окна может быть другим.
const int ImageWidth = 520;
const int ImageHeight = 390;

// Пресеты задают положение двух ползунков, из которых шейдер получает веса материалов.
enum class MaterialPreset
{
    Mirror = 0,
    Glass = 1,
    Matte = 2,
    Custom = 3
};

// Данные одной сферы: геометрия, цвет и доли матовой и стеклянной веток.
struct ObjectSettings
{
    QVector3D center;
    float radius;
    QColor color;
    float glassness;
    float mattiness;
};

// Снимок настроек сцены, сделанный при запуске рендера.
struct RenderSettings
{
    bool orthographic = false;
    QVector3D cameraPosition = QVector3D(0, 2.7f, -7.5f);
    float lightIntensity = 55.0f;
    QVector<ObjectSettings> objects;
};

// Приближённо переводим цвет из интерфейса в линейный RGB, чтобы правильно складывать вклады света.
float toLinear(int channel)
{
    return std::pow(channel / 255.0f, 2.2f);
}

QVector3D shaderColor(const QColor &color)
{
    return QVector3D(toLinear(color.red()), toLinear(color.green()),
                     toLinear(color.blue()));
}

// Сравниваем параметры сцены. При изменении любого из них старые сэмплы описывают уже другую картинку.
bool sameSettings(const RenderSettings &a, const RenderSettings &b)
{
    if (a.orthographic != b.orthographic || a.cameraPosition != b.cameraPosition
            || a.lightIntensity != b.lightIntensity || a.objects.size() != b.objects.size())
        return false;

    for (int i = 0; i < a.objects.size(); ++i) {
        const ObjectSettings &left = a.objects[i];
        const ObjectSettings &right = b.objects[i];
        if (left.center != right.center || left.radius != right.radius
                || left.color != right.color || left.glassness != right.glassness
                || left.mattiness != right.mattiness)
            return false;
    }
    return true;
}

} // namespace

// Этот виджет управляет контекстом OpenGL, запускает расчёт на GPU и показывает результат.
class GpuView : public QOpenGLWidget, protected QOpenGLFunctions_4_3_Core
{
public:
    // Через эту функцию виджет сообщает окну об ошибках, прогрессе и состоянии рендера.
    using RenderCallback = std::function<void(const QString &, int, bool)>;

    // Запрашиваем OpenGL 4.3 Core для вычислительного шейдера и операций с текстурами.
    explicit GpuView(QWidget *parent = nullptr)
        : QOpenGLWidget(parent)
    {
        QSurfaceFormat format;
        format.setVersion(4, 3);
        format.setProfile(QSurfaceFormat::CoreProfile);
        format.setDepthBufferSize(0);
        format.setStencilBufferSize(0);
        setFormat(format);
        setMinimumSize(ImageWidth, ImageHeight);

        // Таймер запрашивает перерисовку примерно каждые 16 мс. Скорость расчёта зависит от GPU.
        m_renderTimer.setInterval(16);
        connect(&m_renderTimer, &QTimer::timeout, this, [this]() { update(); });
    }

    // Удаляем ресурсы OpenGL, пока контекст этого виджета ещё доступен.
    ~GpuView() override
    {
        const bool hasContext = context() && context()->isValid();
        if (hasContext)
            makeCurrent();

        delete m_displayProgram;
        delete m_computeProgram;
        m_displayProgram = nullptr;
        m_computeProgram = nullptr;

        if (hasContext) {
            if (m_accumulationTexture)
                glDeleteTextures(1, &m_accumulationTexture);
            if (m_outputTexture)
                glDeleteTextures(1, &m_outputTexture);
            if (m_vertexArray)
                glDeleteVertexArrays(1, &m_vertexArray);
            doneCurrent();
        }
    }

    void setRenderCallback(RenderCallback callback)
    {
        m_renderCallback = std::move(callback);
    }

    // При старте проверяем настройки. Новый вид сцены требует начать накопление с нуля.
    void startRendering(const RenderSettings &settings, int samplesPerBatch)
    {
        const bool changed = !m_hasSettings || !sameSettings(settings, m_settings);
        if (changed) {
            m_settings = settings;
            m_hasSettings = true;
            m_sampleCount = 0;
            m_resetAccumulation = true;
            m_imageReady = false;
        }

        m_samplesPerBatch = std::max(1, samplesPerBatch);
        m_rendering = true;
        m_renderTimer.start();
        notifyProgress();
        update();
    }

    // Останавливаем новые проходы. Последнее рассчитанное изображение остаётся на экране.
    void stopRendering()
    {
        m_rendering = false;
        m_renderTimer.stop();
        notifyProgress();
    }

    // Меняем число новых путей за проход. Уже накопленные выборки пригодны для той же сцены.
    void setSamplesPerBatch(int samplesPerBatch)
    {
        m_samplesPerBatch = std::max(1, samplesPerBatch);
    }

    // Запоминаем новый размер. Пересоздание текстур произойдёт в paintGL(), где доступен контекст.
    void setRenderSize(int width, int height)
    {
        width = std::max(width, 64);
        height = std::max(height, 64);
        const int currentWidth = m_resizePending ? m_pendingWidth : m_renderWidth;
        const int currentHeight = m_resizePending ? m_pendingHeight : m_renderHeight;
        if (width == currentWidth && height == currentHeight)
            return;

        m_pendingWidth = width;
        m_pendingHeight = height;
        m_resizePending = true;
        m_sampleCount = 0;
        m_resetAccumulation = true;
        m_imageReady = false;
        notifyProgress();
        update();
    }

    bool isRendering() const { return m_rendering; }
    bool isReady() const { return m_ready; }
    QString errorString() const { return m_error; }
    QString rendererName() const { return m_rendererName; }
    int sampleCount() const { return m_sampleCount; }

protected:
    // Qt вызывает эту функцию, когда можно использовать OpenGL. Проверяем контекст и готовим ресурсы.
    void initializeGL() override
    {
        if (!initializeOpenGLFunctions()) {
            reportError(QStringLiteral("Не удалось инициализировать OpenGL 4.3."));
            return;
        }
        m_functionsReady = true;

        const QSurfaceFormat actualFormat = context()->format();
        if (actualFormat.majorVersion() < 4
                || (actualFormat.majorVersion() == 4 && actualFormat.minorVersion() < 3)) {
            reportError(QStringLiteral("Нужен OpenGL 4.3 или новее."));
            return;
        }

        // Узнаём имя рендерера, чтобы показать, какое устройство выполняет команды OpenGL.
        const GLubyte *renderer = glGetString(GL_RENDERER);
        m_rendererName = renderer
                ? QString::fromLatin1(reinterpret_cast<const char *>(renderer))
                : QStringLiteral("неизвестный GPU");
        qInfo().noquote() << "OpenGL renderer:" << m_rendererName;

        // Подключаем вычислительный шейдер, который считает лучи и цвет каждого пикселя.
        m_computeProgram = new QOpenGLShaderProgram;
        if (!m_computeProgram->addShaderFromSourceFile(
                    QOpenGLShader::Compute, QStringLiteral(":/shaders/pathtracer.comp"))
                || !m_computeProgram->link()) {
            reportError(QStringLiteral("Ошибка compute shader: %1")
                        .arg(m_computeProgram->log()));
            return;
        }

        // Подключаем вершинный и фрагментный шейдеры для вывода готовой текстуры.
        m_displayProgram = new QOpenGLShaderProgram;
        if (!m_displayProgram->addShaderFromSourceFile(
                    QOpenGLShader::Vertex, QStringLiteral(":/shaders/display.vert"))
                || !m_displayProgram->addShaderFromSourceFile(
                    QOpenGLShader::Fragment, QStringLiteral(":/shaders/display.frag"))
                || !m_displayProgram->link()) {
            reportError(QStringLiteral("Ошибка шейдера вывода: %1")
                        .arg(m_displayProgram->log()));
            return;
        }

        // RGBA32F хранит сумму RGB и число сэмплов, RGBA8 хранит готовый цвет для показа.
        createTexture(&m_accumulationTexture, GL_RGBA32F, GL_FLOAT);
        createTexture(&m_outputTexture, GL_RGBA8, GL_UNSIGNED_BYTE);

        glGenVertexArrays(1, &m_vertexArray);
        m_ready = true;
    }

    // За одну перерисовку при активном рендере добавляем пачку сэмплов и показываем текущий результат.
    void paintGL() override
    {
        if (!m_functionsReady) {
            QPainter painter(this);
            painter.setPen(Qt::white);
            painter.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap,
                             m_error.isEmpty() ? QStringLiteral("Создание OpenGL-контекста...")
                                               : m_error);
            return;
        }

        // Переводим размер виджета в физические пиксели, чтобы учесть масштаб интерфейса.
        const int pixelWidth = qRound(width() * devicePixelRatioF());
        const int pixelHeight = qRound(height() * devicePixelRatioF());
        glViewport(0, 0, pixelWidth, pixelHeight);
        glClearColor(0.08f, 0.08f, 0.08f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        if (!m_error.isEmpty()) {
            QPainter painter(this);
            painter.setPen(Qt::white);
            painter.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap, m_error);
            return;
        }
        if (!m_ready)
            return;

        // Выполняем отложенное изменение размера при активном контексте OpenGL.
        if (m_resizePending)
            applyRenderResize();

        if (m_rendering)
            renderBatch();

        if (!m_imageReady) {
            QPainter painter(this);
            painter.setPen(Qt::white);
            painter.drawText(rect(), Qt::AlignCenter,
                             QStringLiteral("Нажмите «Начать рендер»"));
            return;
        }

        // Подбираем область вывода с пропорциями текстуры, чтобы картинка не растягивалась.
        const float imageAspect = static_cast<float>(m_renderWidth) / m_renderHeight;
        int viewWidth = pixelWidth;
        int viewHeight = pixelHeight;
        if (static_cast<float>(viewWidth) / viewHeight > imageAspect)
            viewWidth = qRound(viewHeight * imageAspect);
        else
            viewHeight = qRound(viewWidth / imageAspect);
        glViewport((pixelWidth - viewWidth) / 2, (pixelHeight - viewHeight) / 2,
                   viewWidth, viewHeight);

        // Шейдер вывода читает текстуру из слота 0. Один треугольник покрывает всю выбранную область.
        m_displayProgram->bind();
        m_displayProgram->setUniformValue("renderTexture", 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_outputTexture);
        glBindVertexArray(m_vertexArray);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindVertexArray(0);
        m_displayProgram->release();
    }

private:
    RenderSettings m_settings;
    QOpenGLShaderProgram *m_computeProgram = nullptr;
    QOpenGLShaderProgram *m_displayProgram = nullptr;
    GLuint m_accumulationTexture = 0;
    GLuint m_outputTexture = 0;
    GLuint m_vertexArray = 0;
    bool m_ready = false;
    bool m_functionsReady = false;
    bool m_hasSettings = false;
    bool m_resetAccumulation = true;
    bool m_imageReady = false;
    bool m_rendering = false;
    int m_sampleCount = 0;
    int m_samplesPerBatch = 4;
    int m_renderWidth = ImageWidth;
    int m_renderHeight = ImageHeight;
    int m_pendingWidth = ImageWidth;
    int m_pendingHeight = ImageHeight;
    bool m_resizePending = false;
    QString m_error;
    QString m_rendererName;
    RenderCallback m_renderCallback;
    QTimer m_renderTimer;

    // При сбое прекращаем новые проходы и передаём текст ошибки в окно.
    void reportError(const QString &message)
    {
        m_error = message;
        m_ready = false;
        m_rendering = false;
        m_renderTimer.stop();
        qWarning().noquote() << m_error;
        if (m_renderCallback)
            m_renderCallback(m_error, m_sampleCount, false);
        update();
    }

    // Выделяем память под текстуру текущего размера. Линейная фильтрация сглаживает её при масштабировании.
    void createTexture(GLuint *texture, GLint internalFormat, GLenum dataType)
    {
        glGenTextures(1, texture);
        glBindTexture(GL_TEXTURE_2D, *texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, m_renderWidth, m_renderHeight,
                     0, GL_RGBA, dataType, nullptr);
    }

    // Пересоздаём обе текстуры под новый размер. Первый проход начнёт новое накопление.
    void applyRenderResize()
    {
        m_resizePending = false;
        m_renderWidth = m_pendingWidth;
        m_renderHeight = m_pendingHeight;

        if (m_accumulationTexture) {
            glDeleteTextures(1, &m_accumulationTexture);
            m_accumulationTexture = 0;
        }
        if (m_outputTexture) {
            glDeleteTextures(1, &m_outputTexture);
            m_outputTexture = 0;
        }
        // RGBA32F хранит сумму RGB и число сэмплов, RGBA8 хранит готовый цвет для показа.
        createTexture(&m_accumulationTexture, GL_RGBA32F, GL_FLOAT);
        createTexture(&m_outputTexture, GL_RGBA8, GL_UNSIGNED_BYTE);
    }

    void notifyProgress()
    {
        if (m_renderCallback)
            m_renderCallback(QString(), m_sampleCount, m_rendering);
    }

    // Один проход расчёта: собираем параметры сцены, передаём их в GLSL и запускаем группы GPU.
    void renderBatch()
    {
        if (!m_computeProgram->bind()) {
            reportError(QStringLiteral("Не удалось запустить compute shader."));
            return;
        }

        // У первых трёх сфер отдельно передаём центр и радиус, линейный цвет и веса материалов.
        QVector4D sphereData[4];
        QVector4D sphereColor[4];
        QVector4D sphereParams[4];
        for (int i = 0; i < 3; ++i) {
            const ObjectSettings &object = m_settings.objects[i];
            sphereData[i] = QVector4D(object.center, object.radius);
            const QVector3D color = shaderColor(object.color);
            sphereColor[i] = QVector4D(color, 0.0f);
            sphereParams[i] = QVector4D(object.glassness, object.mattiness, 0.0f, 0.0f);
        }

        // Маленькая светящаяся сфера показывает лампу в кадре и отражениях. Прямой свет шейдер считает от её центра.
        sphereData[3] = QVector4D(0.0f, 4.65f, 2.5f, 0.13f);
        const float lightScale = m_settings.lightIntensity / 55.0f;
        sphereColor[3] = QVector4D(18.0f * lightScale, 18.0f * lightScale,
                                   18.0f * lightScale, 1.0f);
        sphereParams[3] = QVector4D(0.0f, 0.0f, 1.0f, 0.0f);

        // Все вызовы шейдера получают одинаковые настройки камеры, света и текущего прохода.
        m_computeProgram->setUniformValue("projectionMode",
                                          m_settings.orthographic ? 1 : 0);
        m_computeProgram->setUniformValue("cameraPosition", m_settings.cameraPosition);
        m_computeProgram->setUniformValue("lightIntensity", m_settings.lightIntensity);
        // Передаём номер первой новой выборки, чтобы следующая пачка продолжала последовательность.
        m_computeProgram->setUniformValue("sampleBase", m_sampleCount);
        const int batchSize = m_samplesPerBatch;
        m_computeProgram->setUniformValue("samplesThisBatch", batchSize);
        m_computeProgram->setUniformValue("resetAccumulation", m_resetAccumulation);
        glUniform2i(m_computeProgram->uniformLocation("renderSize"),
                    m_renderWidth, m_renderHeight);
        m_computeProgram->setUniformValueArray(
            m_computeProgram->uniformLocation("sphereData[0]"), sphereData, 4);
        m_computeProgram->setUniformValueArray(
            m_computeProgram->uniformLocation("sphereColor[0]"), sphereColor, 4);
        m_computeProgram->setUniformValueArray(
            m_computeProgram->uniformLocation("sphereParams[0]"), sphereParams, 4);

        // Шейдер читает и дополняет первую текстуру, а во вторую пишет цвет для показа.
        glBindImageTexture(0, m_accumulationTexture, 0, GL_FALSE, 0,
                           GL_READ_WRITE, GL_RGBA32F);
        glBindImageTexture(1, m_outputTexture, 0, GL_FALSE, 0,
                           GL_WRITE_ONLY, GL_RGBA8);
        // Округляем число групп 8×8 вверх. Шейдер отбрасывает вызовы за границей изображения.
        glDispatchCompute((m_renderWidth + 7) / 8, (m_renderHeight + 7) / 8, 1);
        // Делаем записи GPU видимыми для шейдера вывода и следующего вычислительного прохода.
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        m_computeProgram->release();

        // После запуска пачки обновляем счётчик сэмплов на пиксель для интерфейса и следующего запуска.
        m_sampleCount += batchSize;
        m_resetAccumulation = false;
        m_imageReady = true;
        notifyProgress();
    }
};

// Окно объединяет область изображения и панель, где задаются параметры сцены.
class MainWindow : public QWidget
{
public:
    MainWindow()
    {
        setWindowTitle(QStringLiteral("GPU path tracing — Cornell Box"));
        resize(1320, 820);

        m_view = new GpuView;
        QWidget *controls = makeControls();
        QScrollArea *scroll = new QScrollArea;
        scroll->setWidget(controls);
        scroll->setWidgetResizable(true);
        scroll->setMinimumWidth(360);
        scroll->setMaximumWidth(680);

        QSplitter *splitter = new QSplitter(Qt::Horizontal);
        splitter->addWidget(m_view);
        splitter->addWidget(scroll);
        splitter->setStretchFactor(0, 1);
        splitter->setStretchFactor(1, 0);
        splitter->setChildrenCollapsible(false);
        splitter->setSizes({780, 520});

        QHBoxLayout *layout = new QHBoxLayout(this);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->addWidget(splitter);

        // Обновляем статус и подпись кнопки по сообщениям от виджета рендера.
        m_view->setRenderCallback([this](const QString &error, int samples,
                                         bool rendering) {
            if (!error.isEmpty()) {
                m_statusLabel->setText(error);
                m_renderButton->setEnabled(false);
            } else {
                m_renderButton->setEnabled(true);
                if (rendering) {
                    m_renderButton->setText(QStringLiteral("Остановить"));
                } else if (samples == 0) {
                    m_renderButton->setText(QStringLiteral("Начать рендер"));
                } else {
                    m_renderButton->setText(QStringLiteral("Продолжить"));
                }

                m_statusLabel->setText(QStringLiteral("%1 | %2 сэмплов/пиксел")
                    .arg(m_view->rendererName())
                    .arg(samples));
            }
        });
    }

private:
    GpuView *m_view = nullptr;
    QLabel *m_statusLabel = nullptr;
    QPushButton *m_renderButton = nullptr;
    QComboBox *m_projection = nullptr;
    QSlider *m_qualitySlider = nullptr;
    QLabel *m_qualityLabel = nullptr;
    QDoubleSpinBox *m_cameraX = nullptr;
    QDoubleSpinBox *m_cameraY = nullptr;
    QDoubleSpinBox *m_cameraZ = nullptr;
    QDoubleSpinBox *m_lightIntensity = nullptr;
    QComboBox *m_resolution = nullptr;
    std::array<QComboBox *, 3> m_presets{};
    std::array<QSlider *, 3> m_glassness{};
    std::array<QSlider *, 3> m_mattiness{};
    std::array<QLabel *, 3> m_glassnessLabels{};
    std::array<QLabel *, 3> m_mattinessLabels{};
    std::array<QPushButton *, 3> m_colorButtons{};
    bool m_updatingPreset = false;
    std::array<QColor, 3> m_colors{{
        QColor(195, 195, 195), QColor(200, 235, 70), QColor(155, 105, 55)
    }};

    // У всех числовых полей здесь задаём диапазон, шаг и начальное значение.
    static QDoubleSpinBox *makeSpinBox(double value, double minimum, double maximum,
                                       double step, int decimals = 2)
    {
        QDoubleSpinBox *spin = new QDoubleSpinBox;
        spin->setRange(minimum, maximum);
        spin->setSingleStep(step);
        spin->setDecimals(decimals);
        spin->setValue(value);
        return spin;
    }

    void updateColorButton(int index)
    {
        m_colorButtons[index]->setStyleSheet(
            QStringLiteral("background-color: %1; min-height: 24px;")
                .arg(m_colors[index].name()));
    }

    void updateMaterialLabels(int index)
    {
        m_glassnessLabels[index]->setText(QStringLiteral("%1%")
                                          .arg(m_glassness[index]->value()));
        m_mattinessLabels[index]->setText(QStringLiteral("%1%")
                                          .arg(m_mattiness[index]->value()));
    }

    // Зеркало выставляет оба веса в ноль, стекло выставляет стеклянность в 100%, матовый пресет выставляет матовость в 100%.
    void setMaterialPreset(int index, int preset)
    {
        if (preset == static_cast<int>(MaterialPreset::Custom))
            return;

        m_updatingPreset = true;
        if (preset == static_cast<int>(MaterialPreset::Mirror)) {
            m_glassness[index]->setValue(0);
            m_mattiness[index]->setValue(0);
        } else if (preset == static_cast<int>(MaterialPreset::Glass)) {
            m_glassness[index]->setValue(100);
            m_mattiness[index]->setValue(0);
        } else {
            m_glassness[index]->setValue(0);
            m_mattiness[index]->setValue(100);
        }
        updateMaterialLabels(index);
        m_updatingPreset = false;
    }

    // Создаём поля камеры, света, материалов и качества и связываем их с действиями пользователя.
    QWidget *makeControls()
    {
        QWidget *panel = new QWidget;
        QVBoxLayout *layout = new QVBoxLayout(panel);

        QGroupBox *objectsBox = new QGroupBox(QStringLiteral("Материалы объектов"));
        QVBoxLayout *objectsLayout = new QVBoxLayout(objectsBox);
        const QStringList names{
            QStringLiteral("Сфера 1"), QStringLiteral("Сфера 2"), QStringLiteral("Сфера 3")
        };
        const QStringList materialNames{
            QStringLiteral("Зеркальная"), QStringLiteral("Стеклянная"),
            QStringLiteral("Матовая"), QStringLiteral("Смешанная")
        };
        for (int i = 0; i < 3; ++i) {
            QGroupBox *sphereBox = new QGroupBox(names[i]);
            QFormLayout *sphereForm = new QFormLayout(sphereBox);

            QWidget *presetRow = new QWidget;
            QHBoxLayout *presetLayout = new QHBoxLayout(presetRow);
            presetLayout->setContentsMargins(0, 0, 0, 0);
            m_presets[i] = new QComboBox;
            m_presets[i]->addItems(materialNames);
            m_presets[i]->setCurrentIndex(i);
            m_colorButtons[i] = new QPushButton(QStringLiteral("Цвет"));
            updateColorButton(i);
            presetLayout->addWidget(m_presets[i], 1);
            presetLayout->addWidget(m_colorButtons[i]);
            sphereForm->addRow(QStringLiteral("Пресет"), presetRow);

            // Запоминаем выбранный цвет сферы для следующего запуска с новыми настройками.
            connect(m_colorButtons[i], &QPushButton::clicked, this, [this, i]() {
                const QColor selected = QColorDialog::getColor(
                    m_colors[i], this, QStringLiteral("Цвет объекта"));
                if (selected.isValid()) {
                    m_colors[i] = selected;
                    updateColorButton(i);
                }
            });

            m_glassness[i] = new QSlider(Qt::Horizontal);
            m_glassness[i]->setRange(0, 100);
            m_glassness[i]->setValue(i == 1 ? 100 : 0);
            m_glassness[i]->setAccessibleName(
                QStringLiteral("Стеклянность сферы %1").arg(i + 1));
            m_glassnessLabels[i] = new QLabel;
            QWidget *glassnessRow = new QWidget;
            QHBoxLayout *glassnessLayout = new QHBoxLayout(glassnessRow);
            glassnessLayout->setContentsMargins(0, 0, 0, 0);
            glassnessLayout->addWidget(m_glassness[i], 1);
            glassnessLayout->addWidget(m_glassnessLabels[i]);
            sphereForm->addRow(QStringLiteral("Стеклянность"), glassnessRow);

            m_mattiness[i] = new QSlider(Qt::Horizontal);
            m_mattiness[i]->setRange(0, 100);
            m_mattiness[i]->setValue(i == 2 ? 100 : 0);
            m_mattiness[i]->setAccessibleName(
                QStringLiteral("Матовость сферы %1").arg(i + 1));
            m_mattinessLabels[i] = new QLabel;
            QWidget *mattinessRow = new QWidget;
            QHBoxLayout *mattinessLayout = new QHBoxLayout(mattinessRow);
            mattinessLayout->setContentsMargins(0, 0, 0, 0);
            mattinessLayout->addWidget(m_mattiness[i], 1);
            mattinessLayout->addWidget(m_mattinessLabels[i]);
            sphereForm->addRow(QStringLiteral("Матовость"), mattinessRow);
            updateMaterialLabels(i);

            connect(m_presets[i], QOverload<int>::of(&QComboBox::currentIndexChanged),
                    this, [this, i](int preset) { setMaterialPreset(i, preset); });
            // При ручном движении ползунка отмечаем смешанный пресет. Флаг защищает от этого при применении готового пресета.
            connect(m_glassness[i], &QSlider::valueChanged, this, [this, i](int) {
                updateMaterialLabels(i);
                if (!m_updatingPreset)
                    m_presets[i]->setCurrentIndex(static_cast<int>(MaterialPreset::Custom));
            });
            connect(m_mattiness[i], &QSlider::valueChanged, this, [this, i](int) {
                updateMaterialLabels(i);
                if (!m_updatingPreset)
                    m_presets[i]->setCurrentIndex(static_cast<int>(MaterialPreset::Custom));
            });

            objectsLayout->addWidget(sphereBox);
        }
        QLabel *materialHint = new QLabel(
            QStringLiteral("Стеклянность отвечает за преломление, матовость — за "
                           "рассеяние; остаток приходится на зеркальное отражение."));
        materialHint->setWordWrap(true);
        objectsLayout->addWidget(materialHint);

        QGroupBox *cameraBox = new QGroupBox(QStringLiteral("Камера"));
        QFormLayout *cameraForm = new QFormLayout(cameraBox);
        m_projection = new QComboBox;
        m_projection->addItems({QStringLiteral("Перспективная"),
                                QStringLiteral("Ортографическая")});
        cameraForm->addRow(QStringLiteral("Проекция"), m_projection);
        m_cameraX = makeSpinBox(0, -4, 4, 0.1);
        m_cameraY = makeSpinBox(2.7, 0.2, 4.8, 0.1);
        m_cameraZ = makeSpinBox(-7.5, -15, -3, 0.1);
        cameraForm->addRow(QStringLiteral("Положение X"), m_cameraX);
        cameraForm->addRow(QStringLiteral("Положение Y"), m_cameraY);
        cameraForm->addRow(QStringLiteral("Положение Z"), m_cameraZ);

        QGroupBox *lightBox = new QGroupBox(QStringLiteral("Точечный источник"));
        QFormLayout *lightForm = new QFormLayout(lightBox);
        m_lightIntensity = makeSpinBox(55, 1, 150, 1, 0);
        lightForm->addRow(QStringLiteral("Интенсивность"), m_lightIntensity);

        QGroupBox *qualityBox = new QGroupBox(QStringLiteral("Качество"));
        QFormLayout *qualityForm = new QFormLayout(qualityBox);
        QWidget *qualityRow = new QWidget;
        QHBoxLayout *qualityLayout = new QHBoxLayout(qualityRow);
        qualityLayout->setContentsMargins(0, 0, 0, 0);
        m_qualitySlider = new QSlider(Qt::Horizontal);
        m_qualitySlider->setRange(1, 16);
        m_qualitySlider->setSingleStep(1);
        m_qualitySlider->setPageStep(4);
        m_qualitySlider->setTickInterval(1);
        m_qualitySlider->setTickPosition(QSlider::TicksBelow);
        m_qualitySlider->setValue(4);
        m_qualitySlider->setAccessibleName(QStringLiteral("Сэмплов за кадр"));
        m_qualityLabel = new QLabel(QStringLiteral("4"));
        qualityLayout->addWidget(m_qualitySlider, 1);
        qualityLayout->addWidget(m_qualityLabel);
        qualityForm->addRow(QStringLiteral("Сэмплов за кадр"),
                            qualityRow);
        QLabel *qualityHint = new QLabel(
            QStringLiteral("Рендер идёт непрерывно, пока не нажата «Остановить»."));
        qualityHint->setWordWrap(true);

        QGroupBox *resolutionBox = new QGroupBox(QStringLiteral("Разрешение рендера"));
        QFormLayout *resolutionForm = new QFormLayout(resolutionBox);
        m_resolution = new QComboBox;
        m_resolution->addItem(QStringLiteral("520 × 390"), 520);
        m_resolution->addItem(QStringLiteral("780 × 585"), 780);
        m_resolution->addItem(QStringLiteral("1040 × 780"), 1040);
        m_resolution->addItem(QStringLiteral("1300 × 975"), 1300);
        m_resolution->setCurrentIndex(0);
        resolutionForm->addRow(QStringLiteral("Размер кадра"), m_resolution);

        m_renderButton = new QPushButton(QStringLiteral("Начать рендер"));
        m_statusLabel = new QLabel(QStringLiteral("Нажмите кнопку для запуска"));
        m_statusLabel->setWordWrap(true);
        layout->addWidget(objectsBox);
        layout->addWidget(cameraBox);
        layout->addWidget(lightBox);
        layout->addWidget(qualityBox);
        layout->addWidget(resolutionBox);
        layout->addWidget(qualityHint);
        layout->addWidget(m_renderButton);
        layout->addWidget(m_statusLabel);
        layout->addStretch();

        // Кнопка запускает или останавливает накопление. Качество и разрешение обрабатываются своими сигналами.
        connect(m_renderButton, &QPushButton::clicked, this, [this]() {
            startRender();
        });
        connect(m_qualitySlider, &QSlider::valueChanged, this, [this](int value) {
            m_qualityLabel->setText(QString::number(value));
            m_view->setSamplesPerBatch(value);
        });
        connect(m_resolution, QOverload<int>::of(&QComboBox::currentIndexChanged),
                this, [this](int) {
            const int width = m_resolution->currentData().toInt();
            m_view->setRenderSize(width, width * 3 / 4);
        });
        return panel;
    }

    // Считываем поля интерфейса. Проценты переводим в веса от 0 до 1, положения и радиусы сфер берём из заданной сцены.
    RenderSettings currentSettings() const
    {
        RenderSettings settings;
        settings.cameraPosition = QVector3D(static_cast<float>(m_cameraX->value()),
                                            static_cast<float>(m_cameraY->value()),
                                            static_cast<float>(m_cameraZ->value()));
        settings.orthographic = m_projection->currentIndex() == 1;
        settings.lightIntensity = static_cast<float>(m_lightIntensity->value());

        const std::array<QVector3D, 3> centers{{
            QVector3D(-0.85f, 0.72f, 2.65f),
            QVector3D(0.85f, 0.62f, 3.45f),
            QVector3D(0, 0.43f, 1.35f)
        }};
        const std::array<float, 3> radii{{0.72f, 0.62f, 0.43f}};

        for (int i = 0; i < 3; ++i) {
            settings.objects.append({centers[i], radii[i], m_colors[i],
                                     m_glassness[i]->value() / 100.0f,
                                     m_mattiness[i]->value() / 100.0f});
        }
        return settings;
    }

    // Во время расчёта кнопка останавливает таймер. При запуске передаём рендереру текущие настройки.
    void startRender()
    {
        if (!m_view->errorString().isEmpty()) {
            m_statusLabel->setText(m_view->errorString());
            return;
        }
        if (m_view->isRendering()) {
            m_view->stopRendering();
        } else {
            m_view->startRendering(currentSettings(), m_qualitySlider->value());
        }
    }
};

// Точка входа: создаём приложение и окно, затем запускаем обработку событий Qt.
int main(int argc, char *argv[])
{
    QApplication application(argc, argv);
    MainWindow window;
    window.show();
    return application.exec();
}
