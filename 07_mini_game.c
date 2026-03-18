/*
 * 07_mini_game.c
 *
 * A 3D interactive demo: isometric-ish view of a ground plane with a player
 * cube you move with arrow keys, collectible spinning cubes, per-pixel
 * lighting, depth testing, and multiple matrix uniforms (model/view/projection).
 *
 * GL ES 2.0 version - no VAOs, no core profile, GLSL 100 es shaders.
 *
 * Controls: Arrow keys to move, Q/Escape to quit
 *
 * Compile:  gcc -Wall -g -o 07_mini_game 07_mini_game.c -lGL -lX11 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <GL/gl.h>
#include <GL/glx.h>

/* ================================================================== */
/* 4x4 Matrix math (column-major, OpenGL convention)                  */
/* ================================================================== */

static void mat4_identity(float *m) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_multiply(float *out, const float *a, const float *b) {
    float tmp[16];
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            tmp[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    memcpy(out, tmp, 16 * sizeof(float));
}

static void mat4_perspective(float *m, float fov, float aspect, float znear, float zfar) {
    memset(m, 0, 16 * sizeof(float));
    float f = 1.0f / tanf(fov / 2.0f);
    m[0]  = f / aspect;
    m[5]  = f;
    m[10] = (zfar + znear) / (znear - zfar);
    m[11] = -1.0f;
    m[14] = (2.0f * zfar * znear) / (znear - zfar);
}

static void mat4_lookAt(float *m, float ex, float ey, float ez,
                        float cx, float cy, float cz,
                        float ux, float uy, float uz) {
    float fx = cx - ex, fy = cy - ey, fz = cz - ez;
    float flen = sqrtf(fx*fx + fy*fy + fz*fz);
    fx /= flen; fy /= flen; fz /= flen;

    float sx = fy * uz - fz * uy;
    float sy = fz * ux - fx * uz;
    float sz = fx * uy - fy * ux;
    float slen = sqrtf(sx*sx + sy*sy + sz*sz);
    sx /= slen; sy /= slen; sz /= slen;

    float uux = sy * fz - sz * fy;
    float uuy = sz * fx - sx * fz;
    float uuz = sx * fy - sy * fx;

    mat4_identity(m);
    m[0] = sx;   m[4] = sy;   m[8]  = sz;
    m[1] = uux;  m[5] = uuy;  m[9]  = uuz;
    m[2] = -fx;  m[6] = -fy;  m[10] = -fz;
    m[12] = -(sx * ex + sy * ey + sz * ez);
    m[13] = -(uux * ex + uuy * ey + uuz * ez);
    m[14] = (fx * ex + fy * ey + fz * ez);
}

static void mat4_translate(float *m, float tx, float ty, float tz) {
    mat4_identity(m);
    m[12] = tx; m[13] = ty; m[14] = tz;
}

static void mat4_rotate_y(float *m, float angle) {
    mat4_identity(m);
    float c = cosf(angle), s = sinf(angle);
    m[0] = c;   m[8]  = s;
    m[2] = -s;  m[10] = c;
}

static void mat4_rotate_x(float *m, float angle) {
    mat4_identity(m);
    float c = cosf(angle), s = sinf(angle);
    m[5] = c;   m[9]  = -s;
    m[6] = s;   m[10] = c;
}

static void mat4_scale_uniform(float *m, float s) {
    mat4_identity(m);
    m[0] = s; m[5] = s; m[10] = s;
}

/* ================================================================== */
/* GL function pointers (GL ES 2.0 level - no VAOs)                   */
/* ================================================================== */

typedef GLuint (*PFNGLCREATESHADERPROC)(GLenum);
typedef void   (*PFNGLSHADERSOURCEPROC)(GLuint, GLsizei, const GLchar *const*, const GLint *);
typedef void   (*PFNGLCOMPILESHADERPROC)(GLuint);
typedef void   (*PFNGLGETSHADERIVPROC)(GLuint, GLenum, GLint *);
typedef void   (*PFNGLGETSHADERINFOLOGPROC)(GLuint, GLsizei, GLsizei *, GLchar *);
typedef void   (*PFNGLDELETESHADERPROC)(GLuint);
typedef GLuint (*PFNGLCREATEPROGRAMPROC)(void);
typedef void   (*PFNGLATTACHSHADERPROC)(GLuint, GLuint);
typedef void   (*PFNGLBINDATTRIBLOCATIONPROC)(GLuint, GLuint, const GLchar *);
typedef void   (*PFNGLLINKPROGRAMPROC)(GLuint);
typedef void   (*PFNGLGETPROGRAMIVPROC)(GLuint, GLenum, GLint *);
typedef void   (*PFNGLGETPROGRAMINFOLOGPROC)(GLuint, GLsizei, GLsizei *, GLchar *);
typedef void   (*PFNGLUSEPROGRAMPROC)(GLuint);
typedef void   (*PFNGLDELETEPROGRAMPROC)(GLuint);
typedef void   (*PFNGLGENBUFFERSPROC)(GLsizei, GLuint *);
typedef void   (*PFNGLBINDBUFFERPROC)(GLenum, GLuint);
typedef void   (*PFNGLBUFFERDATAPROC)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void   (*PFNGLDELETEBUFFERSPROC)(GLsizei, const GLuint *);
typedef void   (*PFNGLVERTEXATTRIBPOINTERPROC)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
typedef void   (*PFNGLENABLEVERTEXATTRIBARRAYPROC)(GLuint);
typedef void   (*PFNGLDISABLEVERTEXATTRIBARRAYPROC)(GLuint);
typedef GLint  (*PFNGLGETUNIFORMLOCATIONPROC)(GLuint, const GLchar *);
typedef void   (*PFNGLUNIFORM1FPROC)(GLint, GLfloat);
typedef void   (*PFNGLUNIFORM3FPROC)(GLint, GLfloat, GLfloat, GLfloat);
typedef void   (*PFNGLUNIFORMMATRIX4FVPROC)(GLint, GLsizei, GLboolean, const GLfloat *);

static PFNGLCREATESHADERPROC            glCreateShader_fp;
static PFNGLSHADERSOURCEPROC            glShaderSource_fp;
static PFNGLCOMPILESHADERPROC           glCompileShader_fp;
static PFNGLGETSHADERIVPROC             glGetShaderiv_fp;
static PFNGLGETSHADERINFOLOGPROC        glGetShaderInfoLog_fp;
static PFNGLDELETESHADERPROC            glDeleteShader_fp;
static PFNGLCREATEPROGRAMPROC           glCreateProgram_fp;
static PFNGLATTACHSHADERPROC            glAttachShader_fp;
static PFNGLBINDATTRIBLOCATIONPROC      glBindAttribLocation_fp;
static PFNGLLINKPROGRAMPROC             glLinkProgram_fp;
static PFNGLGETPROGRAMIVPROC            glGetProgramiv_fp;
static PFNGLGETPROGRAMINFOLOGPROC       glGetProgramInfoLog_fp;
static PFNGLUSEPROGRAMPROC              glUseProgram_fp;
static PFNGLDELETEPROGRAMPROC           glDeleteProgram_fp;
static PFNGLGENBUFFERSPROC              glGenBuffers_fp;
static PFNGLBINDBUFFERPROC              glBindBuffer_fp;
static PFNGLBUFFERDATAPROC              glBufferData_fp;
static PFNGLDELETEBUFFERSPROC           glDeleteBuffers_fp;
static PFNGLVERTEXATTRIBPOINTERPROC     glVertexAttribPointer_fp;
static PFNGLENABLEVERTEXATTRIBARRAYPROC glEnableVertexAttribArray_fp;
static PFNGLDISABLEVERTEXATTRIBARRAYPROC glDisableVertexAttribArray_fp;
static PFNGLGETUNIFORMLOCATIONPROC      glGetUniformLocation_fp;
static PFNGLUNIFORM1FPROC              glUniform1f_fp;
static PFNGLUNIFORM3FPROC             glUniform3f_fp;
static PFNGLUNIFORMMATRIX4FVPROC       glUniformMatrix4fv_fp;

#define LOAD_GL_FUNC(name) \
    name##_fp = (typeof(name##_fp))glXGetProcAddress((const GLubyte *)#name); \
    if (!name##_fp) { fprintf(stderr, "Failed to load " #name "\n"); exit(1); }

static void load_gl_functions(void) {
    LOAD_GL_FUNC(glCreateShader);
    LOAD_GL_FUNC(glShaderSource);
    LOAD_GL_FUNC(glCompileShader);
    LOAD_GL_FUNC(glGetShaderiv);
    LOAD_GL_FUNC(glGetShaderInfoLog);
    LOAD_GL_FUNC(glDeleteShader);
    LOAD_GL_FUNC(glCreateProgram);
    LOAD_GL_FUNC(glAttachShader);
    LOAD_GL_FUNC(glBindAttribLocation);
    LOAD_GL_FUNC(glLinkProgram);
    LOAD_GL_FUNC(glGetProgramiv);
    LOAD_GL_FUNC(glGetProgramInfoLog);
    LOAD_GL_FUNC(glUseProgram);
    LOAD_GL_FUNC(glDeleteProgram);
    LOAD_GL_FUNC(glGenBuffers);
    LOAD_GL_FUNC(glBindBuffer);
    LOAD_GL_FUNC(glBufferData);
    LOAD_GL_FUNC(glDeleteBuffers);
    LOAD_GL_FUNC(glVertexAttribPointer);
    LOAD_GL_FUNC(glEnableVertexAttribArray);
    LOAD_GL_FUNC(glDisableVertexAttribArray);
    LOAD_GL_FUNC(glGetUniformLocation);
    LOAD_GL_FUNC(glUniform1f);
    LOAD_GL_FUNC(glUniform3f);
    LOAD_GL_FUNC(glUniformMatrix4fv);
}

static GLuint compile_shader(GLenum type, const char *source) {
    GLuint shader = glCreateShader_fp(type);
    glShaderSource_fp(shader, 1, &source, NULL);
    glCompileShader_fp(shader);
    GLint success;
    glGetShaderiv_fp(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetShaderInfoLog_fp(shader, sizeof(log), NULL, log);
        fprintf(stderr, "Shader compile error (%s):\n%s\n",
                type == GL_VERTEX_SHADER ? "vertex" : "fragment", log);
        exit(1);
    }
    return shader;
}

static GLuint create_program(const char *vert_src, const char *frag_src) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vert_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, frag_src);
    GLuint prog = glCreateProgram_fp();
    glAttachShader_fp(prog, vs);
    glAttachShader_fp(prog, fs);
    /* Bind attribute locations before linking */
    glBindAttribLocation_fp(prog, 0, "a_position");
    glBindAttribLocation_fp(prog, 1, "a_normal");
    glBindAttribLocation_fp(prog, 2, "a_color");
    glLinkProgram_fp(prog);
    GLint success;
    glGetProgramiv_fp(prog, GL_LINK_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetProgramInfoLog_fp(prog, sizeof(log), NULL, log);
        fprintf(stderr, "Link error:\n%s\n", log);
        exit(1);
    }
    glDeleteShader_fp(vs);
    glDeleteShader_fp(fs);
    return prog;
}

static double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* ================================================================== */
/* Cube geometry: 36 vertices (6 faces * 2 triangles * 3 verts)       */
/* Each vertex: position(3) + normal(3) + color(3) = 9 floats         */
/* ================================================================== */

static void make_cube(float *verts, float r, float g, float b) {
    const float V[][9] = {
        /* Front face (z = +0.5), normal = (0,0,1) */
        {-0.5f,-0.5f, 0.5f, 0,0,1, r,g,b}, { 0.5f,-0.5f, 0.5f, 0,0,1, r,g,b},
        { 0.5f, 0.5f, 0.5f, 0,0,1, r,g,b}, {-0.5f,-0.5f, 0.5f, 0,0,1, r,g,b},
        { 0.5f, 0.5f, 0.5f, 0,0,1, r,g,b}, {-0.5f, 0.5f, 0.5f, 0,0,1, r,g,b},
        /* Back face (z = -0.5), normal = (0,0,-1) */
        { 0.5f,-0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f}, {-0.5f,-0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f},
        {-0.5f, 0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f}, { 0.5f,-0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f},
        {-0.5f, 0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f}, { 0.5f, 0.5f,-0.5f, 0,0,-1, r*0.8f,g*0.8f,b*0.8f},
        /* Top face (y = +0.5), normal = (0,1,0) */
        {-0.5f, 0.5f, 0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f}, { 0.5f, 0.5f, 0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f},
        { 0.5f, 0.5f,-0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f}, {-0.5f, 0.5f, 0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f},
        { 0.5f, 0.5f,-0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f}, {-0.5f, 0.5f,-0.5f, 0,1,0, r*1.0f,g*1.0f,b*1.0f},
        /* Bottom face (y = -0.5), normal = (0,-1,0) */
        {-0.5f,-0.5f,-0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f}, { 0.5f,-0.5f,-0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f},
        { 0.5f,-0.5f, 0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f}, {-0.5f,-0.5f,-0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f},
        { 0.5f,-0.5f, 0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f}, {-0.5f,-0.5f, 0.5f, 0,-1,0, r*0.5f,g*0.5f,b*0.5f},
        /* Right face (x = +0.5), normal = (1,0,0) */
        { 0.5f,-0.5f, 0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f}, { 0.5f,-0.5f,-0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f},
        { 0.5f, 0.5f,-0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f}, { 0.5f,-0.5f, 0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f},
        { 0.5f, 0.5f,-0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f}, { 0.5f, 0.5f, 0.5f, 1,0,0, r*0.9f,g*0.9f,b*0.9f},
        /* Left face (x = -0.5), normal = (-1,0,0) */
        {-0.5f,-0.5f,-0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f}, {-0.5f,-0.5f, 0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f},
        {-0.5f, 0.5f, 0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f}, {-0.5f,-0.5f,-0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f},
        {-0.5f, 0.5f, 0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f}, {-0.5f, 0.5f,-0.5f, -1,0,0, r*0.7f,g*0.7f,b*0.7f},
    };
    memcpy(verts, V, 36 * 9 * sizeof(float));
}

/* Helper to set up vertex attribs and draw, then disable */
static void draw_mesh(GLuint vbo, int vertex_count) {
    glBindBuffer_fp(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer_fp(0, 3, GL_FLOAT, GL_FALSE, 9*sizeof(float), (void*)0);
    glEnableVertexAttribArray_fp(0);
    glVertexAttribPointer_fp(1, 3, GL_FLOAT, GL_FALSE, 9*sizeof(float), (void*)(3*sizeof(float)));
    glEnableVertexAttribArray_fp(1);
    glVertexAttribPointer_fp(2, 3, GL_FLOAT, GL_FALSE, 9*sizeof(float), (void*)(6*sizeof(float)));
    glEnableVertexAttribArray_fp(2);

    glDrawArrays(GL_TRIANGLES, 0, vertex_count);

    glDisableVertexAttribArray_fp(0);
    glDisableVertexAttribArray_fp(1);
    glDisableVertexAttribArray_fp(2);
}

/* ================================================================== */
/* Main                                                               */
/* ================================================================== */

#define NUM_COLLECTIBLES 6
#define GROUND_SIZE 8.0f

int main(void) {
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) { fprintf(stderr, "Cannot open display\n"); return 1; }

    /* Request a simple RGBA+depth visual via GLX 1.3 FBConfig */
    static int fb_attribs[] = {
        GLX_X_RENDERABLE,  True,
        GLX_DRAWABLE_TYPE,  GLX_WINDOW_BIT,
        GLX_RENDER_TYPE,    GLX_RGBA_BIT,
        GLX_DOUBLEBUFFER,   True,
        GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8,
        GLX_DEPTH_SIZE, 24,
        None
    };

    int fb_count;
    GLXFBConfig *fbc = glXChooseFBConfig(dpy, DefaultScreen(dpy), fb_attribs, &fb_count);
    if (!fbc || fb_count == 0) { fprintf(stderr, "No FBConfig\n"); return 1; }
    GLXFBConfig chosen = fbc[0];
    XFree(fbc);

    XVisualInfo *vi = glXGetVisualFromFBConfig(dpy, chosen);
    if (!vi) { fprintf(stderr, "No visual\n"); return 1; }

    Colormap cmap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    XSetWindowAttributes swa;
    swa.colormap = cmap;
    swa.event_mask = ExposureMask | KeyPressMask | KeyReleaseMask | StructureNotifyMask;
    swa.border_pixel = 0;

    Window win = XCreateWindow(dpy, RootWindow(dpy, vi->screen),
                               0, 0, 800, 600, 0,
                               vi->depth, InputOutput, vi->visual,
                               CWColormap | CWEventMask | CWBorderPixel, &swa);
    XFree(vi);
    XStoreName(dpy, win, "07 - 3D Cube Game (Arrow Keys, Q to Quit)");
    XMapWindow(dpy, win);

    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);

    /* Create a plain GL 2.0 compatibility context (no core profile) */
    GLXContext ctx = glXCreateNewContext(dpy, chosen, GLX_RGBA_TYPE, NULL, True);
    if (!ctx) { fprintf(stderr, "Failed to create GL context\n"); return 1; }
    glXMakeCurrent(dpy, win, ctx);

    printf("GL_RENDERER: %s\n", glGetString(GL_RENDERER));
    printf("GL_VERSION:  %s\n", glGetString(GL_VERSION));
    fflush(stdout);

    load_gl_functions();

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    /* ================================================================ */
    /* Ground shader: grid pattern (no fwidth - not available in ES 2)  */
    /* ================================================================ */

    const char *ground_vs =
        "#version 110\n"
        "attribute vec3 a_position;\n"
        "attribute vec3 a_normal;\n"
        "attribute vec3 a_color;\n"
        "varying vec3 v_worldPos;\n"
        "uniform mat4 u_mvp;\n"
        "void main() {\n"
        "    gl_Position = u_mvp * vec4(a_position, 1.0);\n"
        "    v_worldPos = a_position;\n"
        "}\n";

    const char *ground_fs =
        "#version 110\n"
        "varying vec3 v_worldPos;\n"
        "uniform float u_time;\n"
        "\n"
        "void main() {\n"
        "    vec2 grid_uv = v_worldPos.xz;\n"
        "    vec2 f = fract(grid_uv);\n"
        "\n"
        "    // Grid lines without fwidth (hard edges)\n"
        "    float lineW = 0.05;\n"
        "    vec2 grid = step(vec2(lineW), f) * step(vec2(lineW), vec2(1.0) - f);\n"
        "    float line = 1.0 - grid.x * grid.y;\n"
        "\n"
        "    float checker = mod(floor(v_worldPos.x) + floor(v_worldPos.z), 2.0);\n"
        "    vec3 tileA = vec3(0.15, 0.20, 0.15);\n"
        "    vec3 tileB = vec3(0.10, 0.14, 0.10);\n"
        "    vec3 base = mix(tileA, tileB, checker);\n"
        "\n"
        "    float pulse = 0.4 + 0.1 * sin(u_time * 0.8);\n"
        "    vec3 lineCol = vec3(0.3, 0.5, 0.3) * pulse;\n"
        "\n"
        "    vec3 color = mix(base, lineCol, line * 0.6);\n"
        "\n"
        "    float dist = length(v_worldPos.xz);\n"
        "    float fade = 1.0 - smoothstep(5.0, 8.0, dist);\n"
        "    color *= fade;\n"
        "\n"
        "    gl_FragColor = vec4(color, 1.0);\n"
        "}\n";

    GLuint ground_prog = create_program(ground_vs, ground_fs);

    /* ================================================================ */
    /* Object shader: per-pixel Lambertian + specular lighting          */
    /* ================================================================ */

    const char *obj_vs =
        "#version 110\n"
        "attribute vec3 a_position;\n"
        "attribute vec3 a_normal;\n"
        "attribute vec3 a_color;\n"
        "varying vec3 v_worldPos;\n"
        "varying vec3 v_normal;\n"
        "varying vec3 v_color;\n"
        "uniform mat4 u_mvp;\n"
        "uniform mat4 u_model;\n"
        "void main() {\n"
        "    vec4 worldPos = u_model * vec4(a_position, 1.0);\n"
        "    gl_Position = u_mvp * vec4(a_position, 1.0);\n"
        "    v_worldPos = worldPos.xyz;\n"
        "    v_normal = mat3(u_model[0].xyz, u_model[1].xyz, u_model[2].xyz) * a_normal;\n"
        "    v_color = a_color;\n"
        "}\n";

    const char *obj_fs =
        "#version 110\n"
        "varying vec3 v_worldPos;\n"
        "varying vec3 v_normal;\n"
        "varying vec3 v_color;\n"
        "uniform float u_time;\n"
        "uniform vec3 u_lightPos;\n"
        "uniform vec3 u_camPos;\n"
        "\n"
        "void main() {\n"
        "    vec3 N = normalize(v_normal);\n"
        "    vec3 L = normalize(u_lightPos - v_worldPos);\n"
        "    vec3 V = normalize(u_camPos - v_worldPos);\n"
        "    vec3 H = normalize(L + V);\n"
        "\n"
        "    vec3 ambient = v_color * 0.15;\n"
        "    float diff = max(dot(N, L), 0.0);\n"
        "    vec3 diffuse = v_color * diff * 0.7;\n"
        "    float spec = pow(max(dot(N, H), 0.0), 32.0);\n"
        "    vec3 specular = vec3(1.0) * spec * 0.4;\n"
        "\n"
        "    float dist = length(u_lightPos - v_worldPos);\n"
        "    float atten = 1.0 / (1.0 + 0.05 * dist * dist);\n"
        "\n"
        "    vec3 color = ambient + (diffuse + specular) * atten;\n"
        "    gl_FragColor = vec4(color, 1.0);\n"
        "}\n";

    GLuint obj_prog = create_program(obj_vs, obj_fs);

    /* Get uniform locations */
    GLint ground_mvp_loc  = glGetUniformLocation_fp(ground_prog, "u_mvp");
    GLint ground_time_loc = glGetUniformLocation_fp(ground_prog, "u_time");

    GLint obj_mvp_loc     = glGetUniformLocation_fp(obj_prog, "u_mvp");
    GLint obj_model_loc   = glGetUniformLocation_fp(obj_prog, "u_model");
    GLint obj_time_loc    = glGetUniformLocation_fp(obj_prog, "u_time");
    GLint obj_light_loc   = glGetUniformLocation_fp(obj_prog, "u_lightPos");
    GLint obj_cam_loc     = glGetUniformLocation_fp(obj_prog, "u_camPos");

    /* ================================================================ */
    /* Ground geometry: large flat quad at y=0                          */
    /* ================================================================ */

    float S = GROUND_SIZE;
    float ground_verts[] = {
        -S, 0, -S,   0,1,0,  0,0,0,
         S, 0, -S,   0,1,0,  0,0,0,
         S, 0,  S,   0,1,0,  0,0,0,
        -S, 0, -S,   0,1,0,  0,0,0,
         S, 0,  S,   0,1,0,  0,0,0,
        -S, 0,  S,   0,1,0,  0,0,0,
    };

    GLuint ground_vbo;
    glGenBuffers_fp(1, &ground_vbo);
    glBindBuffer_fp(GL_ARRAY_BUFFER, ground_vbo);
    glBufferData_fp(GL_ARRAY_BUFFER, sizeof(ground_verts), ground_verts, GL_STATIC_DRAW);

    /* ================================================================ */
    /* Cube geometry (shared by player and collectibles)                */
    /* ================================================================ */

    float player_cube[36 * 9];
    make_cube(player_cube, 0.2f, 0.5f, 1.0f);

    GLuint player_vbo;
    glGenBuffers_fp(1, &player_vbo);
    glBindBuffer_fp(GL_ARRAY_BUFFER, player_vbo);
    glBufferData_fp(GL_ARRAY_BUFFER, sizeof(player_cube), player_cube, GL_STATIC_DRAW);

    float gem_cube[36 * 9];
    make_cube(gem_cube, 1.0f, 0.85f, 0.1f);

    GLuint gem_vbo;
    glGenBuffers_fp(1, &gem_vbo);
    glBindBuffer_fp(GL_ARRAY_BUFFER, gem_vbo);
    glBufferData_fp(GL_ARRAY_BUFFER, sizeof(gem_cube), gem_cube, GL_STATIC_DRAW);

    /* ================================================================ */
    /* Game state                                                       */
    /* ================================================================ */

    float player_x = 0.0f, player_z = 0.0f;
    const float move_speed = 0.06f;
    int score = 0;

    float gems[NUM_COLLECTIBLES][2] = {
        { 3.0f,  2.0f},
        {-2.0f,  4.0f},
        { 4.0f, -3.0f},
        {-3.0f, -2.0f},
        { 1.0f, -4.0f},
        {-4.0f,  1.0f},
    };
    int gem_alive[NUM_COLLECTIBLES] = {1,1,1,1,1,1};

    int key_left = 0, key_right = 0, key_up = 0, key_down = 0;

    glClearColor(0.02f, 0.02f, 0.05f, 1.0f);

    double start_time = get_time();
    struct timespec sleep_ts = {0, 25000000};

    printf("\n=== 3D Cube Game ===\n");
    printf("Move with arrow keys. Collect the gold cubes!\n");
    printf("Press Q or Escape to quit.\n\n");
    fflush(stdout);

    int running = 1;
    while (running) {
        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            switch (ev.type) {
                case KeyPress: {
                    KeySym ks = XLookupKeysym(&ev.xkey, 0);
                    if (ks == XK_q || ks == XK_Escape) running = 0;
                    else if (ks == XK_Left  || ks == XK_a) key_left  = 1;
                    else if (ks == XK_Right || ks == XK_d) key_right = 1;
                    else if (ks == XK_Up    || ks == XK_w) key_up    = 1;
                    else if (ks == XK_Down  || ks == XK_s) key_down  = 1;
                    break;
                }
                case KeyRelease: {
                    KeySym ks = XLookupKeysym(&ev.xkey, 0);
                    if (ks == XK_Left  || ks == XK_a) key_left  = 0;
                    else if (ks == XK_Right || ks == XK_d) key_right = 0;
                    else if (ks == XK_Up    || ks == XK_w) key_up    = 0;
                    else if (ks == XK_Down  || ks == XK_s) key_down  = 0;
                    break;
                }
                case ClientMessage:
                    if ((Atom)ev.xclient.data.l[0] == wm_delete) running = 0;
                    break;
            }
        }

        if (key_left)  player_x -= move_speed;
        if (key_right) player_x += move_speed;
        if (key_up)    player_z -= move_speed;
        if (key_down)  player_z += move_speed;

        float bound = GROUND_SIZE - 0.5f;
        if (player_x < -bound) player_x = -bound;
        if (player_x >  bound) player_x =  bound;
        if (player_z < -bound) player_z = -bound;
        if (player_z >  bound) player_z =  bound;

        for (int i = 0; i < NUM_COLLECTIBLES; i++) {
            if (!gem_alive[i]) continue;
            float dx = player_x - gems[i][0];
            float dz = player_z - gems[i][1];
            if (dx*dx + dz*dz < 0.8f) {
                gem_alive[i] = 0;
                score++;
                printf("Collected! Score: %d/%d\n", score, NUM_COLLECTIBLES);
                fflush(stdout);
                if (score == NUM_COLLECTIBLES) {
                    printf("*** You collected them all! ***\n");
                    fflush(stdout);
                }
            }
        }

        float t = (float)(get_time() - start_time);

        float cam_angle = t * 0.15f;
        float cam_dist = 10.0f;
        float cam_height = 7.0f;
        float cam_x = player_x + cam_dist * sinf(cam_angle);
        float cam_z = player_z + cam_dist * cosf(cam_angle);
        float cam_y = cam_height;

        float light_x = 3.0f * sinf(t * 0.7f);
        float light_y = 5.0f;
        float light_z = 3.0f * cosf(t * 0.7f);

        float proj[16], view[16], vp[16];
        mat4_perspective(proj, 45.0f * 3.14159f / 180.0f, 800.0f / 600.0f, 0.1f, 50.0f);
        mat4_lookAt(view, cam_x, cam_y, cam_z,
                    player_x, 0.5f, player_z,
                    0, 1, 0);
        mat4_multiply(vp, proj, view);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        /* Draw ground */
        glUseProgram_fp(ground_prog);
        glUniformMatrix4fv_fp(ground_mvp_loc, 1, GL_FALSE, vp);
        glUniform1f_fp(ground_time_loc, t);
        draw_mesh(ground_vbo, 6);

        /* Draw objects */
        glUseProgram_fp(obj_prog);
        glUniform1f_fp(obj_time_loc, t);
        glUniform3f_fp(obj_light_loc, light_x, light_y, light_z);
        glUniform3f_fp(obj_cam_loc, cam_x, cam_y, cam_z);

        /* Player cube */
        {
            float trans[16], ry[16], model[16], mvp[16];
            mat4_translate(trans, player_x, 0.5f, player_z);
            mat4_rotate_y(ry, t * 1.5f);
            mat4_multiply(model, trans, ry);
            mat4_multiply(mvp, vp, model);
            glUniformMatrix4fv_fp(obj_mvp_loc, 1, GL_FALSE, mvp);
            glUniformMatrix4fv_fp(obj_model_loc, 1, GL_FALSE, model);
            draw_mesh(player_vbo, 36);
        }

        /* Collectible cubes */
        for (int i = 0; i < NUM_COLLECTIBLES; i++) {
            if (!gem_alive[i]) continue;

            float trans[16], ry[16], rx[16], sc[16], model[16], tmp[16], mvp[16];
            float hover = 0.5f + 0.2f * sinf(t * 2.0f + i * 1.2f);
            mat4_translate(trans, gems[i][0], hover, gems[i][1]);
            mat4_rotate_y(ry, t * 3.0f + i * 0.8f);
            mat4_rotate_x(rx, t * 2.0f + i * 1.5f);
            mat4_scale_uniform(sc, 0.4f);

            mat4_multiply(tmp, ry, rx);
            mat4_multiply(model, tmp, sc);
            mat4_multiply(tmp, trans, model);
            memcpy(model, tmp, sizeof(model));

            mat4_multiply(mvp, vp, model);
            glUniformMatrix4fv_fp(obj_mvp_loc, 1, GL_FALSE, mvp);
            glUniformMatrix4fv_fp(obj_model_loc, 1, GL_FALSE, model);
            draw_mesh(gem_vbo, 36);
        }

        glXSwapBuffers(dpy, win);
        nanosleep(&sleep_ts, NULL);
    }

    /* Cleanup */
    glDeleteBuffers_fp(1, &ground_vbo);
    glDeleteBuffers_fp(1, &player_vbo);
    glDeleteBuffers_fp(1, &gem_vbo);
    glDeleteProgram_fp(ground_prog);
    glDeleteProgram_fp(obj_prog);
    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);

    printf("Final score: %d/%d\n", score, NUM_COLLECTIBLES);
    return 0;
}
