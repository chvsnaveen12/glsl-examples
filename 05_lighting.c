/*
 * 05_lighting.c
 *
 * Per-pixel Lambertian diffuse lighting with a rotating light.
 * GL 2.0 compat profile, GLSL 110, no VAOs.
 *
 * Compile:  gcc -Wall -g -o 05_lighting 05_lighting.c -lGL -lX11 -lm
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
typedef void   (*PFNGLUNIFORM3FPROC)(GLint, GLfloat, GLfloat, GLfloat);

static PFNGLCREATESHADERPROC glCreateShader_fp;
static PFNGLSHADERSOURCEPROC glShaderSource_fp;
static PFNGLCOMPILESHADERPROC glCompileShader_fp;
static PFNGLGETSHADERIVPROC glGetShaderiv_fp;
static PFNGLGETSHADERINFOLOGPROC glGetShaderInfoLog_fp;
static PFNGLDELETESHADERPROC glDeleteShader_fp;
static PFNGLCREATEPROGRAMPROC glCreateProgram_fp;
static PFNGLATTACHSHADERPROC glAttachShader_fp;
static PFNGLBINDATTRIBLOCATIONPROC glBindAttribLocation_fp;
static PFNGLLINKPROGRAMPROC glLinkProgram_fp;
static PFNGLGETPROGRAMIVPROC glGetProgramiv_fp;
static PFNGLGETPROGRAMINFOLOGPROC glGetProgramInfoLog_fp;
static PFNGLUSEPROGRAMPROC glUseProgram_fp;
static PFNGLDELETEPROGRAMPROC glDeleteProgram_fp;
static PFNGLGENBUFFERSPROC glGenBuffers_fp;
static PFNGLBINDBUFFERPROC glBindBuffer_fp;
static PFNGLBUFFERDATAPROC glBufferData_fp;
static PFNGLDELETEBUFFERSPROC glDeleteBuffers_fp;
static PFNGLVERTEXATTRIBPOINTERPROC glVertexAttribPointer_fp;
static PFNGLENABLEVERTEXATTRIBARRAYPROC glEnableVertexAttribArray_fp;
static PFNGLDISABLEVERTEXATTRIBARRAYPROC glDisableVertexAttribArray_fp;
static PFNGLGETUNIFORMLOCATIONPROC glGetUniformLocation_fp;
static PFNGLUNIFORM3FPROC glUniform3f_fp;

#define LOAD_GL_FUNC(name) \
    name##_fp = (typeof(name##_fp))glXGetProcAddress((const GLubyte *)#name); \
    if (!name##_fp) { fprintf(stderr, "Failed to load " #name "\n"); exit(1); }

static void load_gl_functions(void) {
    LOAD_GL_FUNC(glCreateShader); LOAD_GL_FUNC(glShaderSource);
    LOAD_GL_FUNC(glCompileShader); LOAD_GL_FUNC(glGetShaderiv);
    LOAD_GL_FUNC(glGetShaderInfoLog); LOAD_GL_FUNC(glDeleteShader);
    LOAD_GL_FUNC(glCreateProgram); LOAD_GL_FUNC(glAttachShader);
    LOAD_GL_FUNC(glBindAttribLocation); LOAD_GL_FUNC(glLinkProgram);
    LOAD_GL_FUNC(glGetProgramiv); LOAD_GL_FUNC(glGetProgramInfoLog);
    LOAD_GL_FUNC(glUseProgram); LOAD_GL_FUNC(glDeleteProgram);
    LOAD_GL_FUNC(glGenBuffers); LOAD_GL_FUNC(glBindBuffer);
    LOAD_GL_FUNC(glBufferData); LOAD_GL_FUNC(glDeleteBuffers);
    LOAD_GL_FUNC(glVertexAttribPointer); LOAD_GL_FUNC(glEnableVertexAttribArray);
    LOAD_GL_FUNC(glDisableVertexAttribArray);
    LOAD_GL_FUNC(glGetUniformLocation); LOAD_GL_FUNC(glUniform3f);
}

static GLuint compile_shader(GLenum type, const char *source) {
    GLuint shader = glCreateShader_fp(type);
    glShaderSource_fp(shader, 1, &source, NULL);
    glCompileShader_fp(shader);
    GLint success;
    glGetShaderiv_fp(shader, GL_COMPILE_STATUS, &success);
    if (!success) { char log[512]; glGetShaderInfoLog_fp(shader, sizeof(log), NULL, log);
        fprintf(stderr, "Shader compile error (%s):\n%s\n", type == GL_VERTEX_SHADER ? "vertex" : "fragment", log); exit(1); }
    return shader;
}

static GLuint create_program(const char *vert_src, const char *frag_src) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vert_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, frag_src);
    GLuint prog = glCreateProgram_fp();
    glAttachShader_fp(prog, vs); glAttachShader_fp(prog, fs);
    glBindAttribLocation_fp(prog, 0, "a_position");
    glBindAttribLocation_fp(prog, 1, "a_normal");
    glLinkProgram_fp(prog);
    GLint success; glGetProgramiv_fp(prog, GL_LINK_STATUS, &success);
    if (!success) { char log[512]; glGetProgramInfoLog_fp(prog, sizeof(log), NULL, log);
        fprintf(stderr, "Link error:\n%s\n", log); exit(1); }
    glDeleteShader_fp(vs); glDeleteShader_fp(fs);
    return prog;
}

static double get_time(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec / 1e9; }

int main(void) {
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) { fprintf(stderr, "Cannot open X display\n"); return 1; }

    static int fb_attribs[] = {
        GLX_X_RENDERABLE, True, GLX_DRAWABLE_TYPE, GLX_WINDOW_BIT,
        GLX_RENDER_TYPE, GLX_RGBA_BIT, GLX_DOUBLEBUFFER, True,
        GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8,
        GLX_DEPTH_SIZE, 24, None
    };
    int fb_count;
    GLXFBConfig *fbc = glXChooseFBConfig(dpy, DefaultScreen(dpy), fb_attribs, &fb_count);
    if (!fbc || fb_count == 0) { fprintf(stderr, "No FBConfig\n"); return 1; }
    GLXFBConfig chosen = fbc[0]; XFree(fbc);

    XVisualInfo *vi = glXGetVisualFromFBConfig(dpy, chosen);
    if (!vi) { fprintf(stderr, "No visual\n"); return 1; }
    Colormap cmap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    XSetWindowAttributes swa = { .colormap = cmap, .border_pixel = 0,
        .event_mask = ExposureMask | KeyPressMask | StructureNotifyMask };
    Window win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 0, 0, 800, 600, 0,
                               vi->depth, InputOutput, vi->visual, CWColormap | CWEventMask | CWBorderPixel, &swa);
    XFree(vi);
    XStoreName(dpy, win, "05 - Lighting (Lambertian Diffuse with Rotating Light)");
    XMapWindow(dpy, win);
    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);

    GLXContext ctx = glXCreateNewContext(dpy, chosen, GLX_RGBA_TYPE, NULL, True);
    if (!ctx) { fprintf(stderr, "Failed to create GL context\n"); return 1; }
    glXMakeCurrent(dpy, win, ctx);
    printf("GL_RENDERER: %s\n", glGetString(GL_RENDERER));
    printf("GL_VERSION:  %s\n", glGetString(GL_VERSION));
    load_gl_functions();

    const char *vert_src =
        "#version 110\n"
        "attribute vec3 a_position;\n"
        "attribute vec3 a_normal;\n"
        "varying vec3 v_worldPos;\n"
        "varying vec3 v_normal;\n"
        "void main() {\n"
        "    gl_Position = vec4(a_position, 1.0);\n"
        "    v_worldPos = a_position;\n"
        "    v_normal = a_normal;\n"
        "}\n";

    const char *frag_src =
        "#version 110\n"
        "varying vec3 v_worldPos;\n"
        "varying vec3 v_normal;\n"
        "uniform vec3 u_lightPos;\n"
        "void main() {\n"
        "    vec3 objectColor = vec3(0.4, 0.6, 0.8);\n"
        "    vec3 lightColor  = vec3(1.0, 1.0, 0.9);\n"
        "    float ambientStrength = 0.15;\n"
        "    vec3 ambient = ambientStrength * lightColor;\n"
        "    vec3 norm = normalize(v_normal);\n"
        "    vec3 lightDir = normalize(u_lightPos - v_worldPos);\n"
        "    float diff = max(dot(norm, lightDir), 0.0);\n"
        "    vec3 diffuse = diff * lightColor;\n"
        "    vec3 result = (ambient + diffuse) * objectColor;\n"
        "    gl_FragColor = vec4(result, 1.0);\n"
        "}\n";

    GLuint prog = create_program(vert_src, frag_src);
    GLint lightPos_loc = glGetUniformLocation_fp(prog, "u_lightPos");

    /* 6 vertices (2 triangles) for a quad, each with position (vec3) + normal (vec3) */
    float vertices[] = {
        -0.8f, -0.8f, 0.0f,  0.0f, 0.0f, 1.0f,
         0.8f, -0.8f, 0.0f,  0.0f, 0.0f, 1.0f,
         0.8f,  0.8f, 0.0f,  0.0f, 0.0f, 1.0f,
        -0.8f, -0.8f, 0.0f,  0.0f, 0.0f, 1.0f,
         0.8f,  0.8f, 0.0f,  0.0f, 0.0f, 1.0f,
        -0.8f,  0.8f, 0.0f,  0.0f, 0.0f, 1.0f
    };

    GLuint vbo;
    glGenBuffers_fp(1, &vbo);
    glBindBuffer_fp(GL_ARRAY_BUFFER, vbo);
    glBufferData_fp(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);
    double start_time = get_time();
    struct timespec sleep_ts = {0, 16000000};

    int running = 1;
    while (running) {
        while (XPending(dpy)) {
            XEvent ev; XNextEvent(dpy, &ev);
            if (ev.type == KeyPress) { KeySym ks = XLookupKeysym(&ev.xkey, 0); if (ks == XK_q || ks == XK_Escape) running = 0; }
            else if (ev.type == ClientMessage && (Atom)ev.xclient.data.l[0] == wm_delete) running = 0;
        }

        double t = get_time() - start_time;
        float lx = 0.8f * cosf((float)t);
        float ly = 0.8f * sinf((float)t);
        float lz = 1.0f;

        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram_fp(prog);
        glUniform3f_fp(lightPos_loc, lx, ly, lz);

        glBindBuffer_fp(GL_ARRAY_BUFFER, vbo);
        glVertexAttribPointer_fp(0, 3, GL_FLOAT, GL_FALSE, 6*sizeof(float), (void*)0);
        glEnableVertexAttribArray_fp(0);
        glVertexAttribPointer_fp(1, 3, GL_FLOAT, GL_FALSE, 6*sizeof(float), (void*)(3*sizeof(float)));
        glEnableVertexAttribArray_fp(1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDisableVertexAttribArray_fp(0);
        glDisableVertexAttribArray_fp(1);

        glXSwapBuffers(dpy, win);
        nanosleep(&sleep_ts, NULL);
    }

    glDeleteBuffers_fp(1, &vbo);
    glDeleteProgram_fp(prog);
    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    return 0;
}
