/*
 * 04_textured_quad.c
 *
 * Texture mapping on a quad (two triangles) with a procedural checkerboard.
 * GL 2.0 compat profile, GLSL 110, no VAOs.
 *
 * Compile:  gcc -Wall -g -o 04_textured_quad 04_textured_quad.c -lGL -lX11 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
typedef void   (*PFNGLUNIFORM1IPROC)(GLint, GLint);
typedef void   (*PFNGLACTIVETEXTUREPROC)(GLenum);
typedef void   (*PFNGLGENERATEMIPMAPPROC)(GLenum);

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
static PFNGLUNIFORM1IPROC glUniform1i_fp;
static PFNGLACTIVETEXTUREPROC glActiveTexture_fp;
static PFNGLGENERATEMIPMAPPROC glGenerateMipmap_fp;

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
    LOAD_GL_FUNC(glGetUniformLocation); LOAD_GL_FUNC(glUniform1i);
    LOAD_GL_FUNC(glActiveTexture); LOAD_GL_FUNC(glGenerateMipmap);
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
    glBindAttribLocation_fp(prog, 1, "a_uv");
    glLinkProgram_fp(prog);
    GLint success; glGetProgramiv_fp(prog, GL_LINK_STATUS, &success);
    if (!success) { char log[512]; glGetProgramInfoLog_fp(prog, sizeof(log), NULL, log);
        fprintf(stderr, "Link error:\n%s\n", log); exit(1); }
    glDeleteShader_fp(vs); glDeleteShader_fp(fs);
    return prog;
}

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
    XStoreName(dpy, win, "04 - Textured Quad (Procedural Checkerboard)");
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
        "attribute vec2 a_uv;\n"
        "varying vec2 v_uv;\n"
        "void main() {\n"
        "    gl_Position = vec4(a_position, 1.0);\n"
        "    v_uv = a_uv;\n"
        "}\n";

    const char *frag_src =
        "#version 110\n"
        "varying vec2 v_uv;\n"
        "uniform sampler2D u_texture;\n"
        "void main() {\n"
        "    gl_FragColor = texture2D(u_texture, v_uv);\n"
        "}\n";

    GLuint prog = create_program(vert_src, frag_src);

    glUseProgram_fp(prog);
    GLint tex_loc = glGetUniformLocation_fp(prog, "u_texture");
    glUniform1i_fp(tex_loc, 0);

    /* 4 vertices: position (vec3) + UV (vec2) */
    float vertices[] = {
        -0.5f, -0.5f, 0.0f,   0.0f, 0.0f,
         0.5f, -0.5f, 0.0f,   1.0f, 0.0f,
         0.5f,  0.5f, 0.0f,   1.0f, 1.0f,
        -0.5f,  0.5f, 0.0f,   0.0f, 1.0f
    };

    unsigned int indices[] = {
        0, 1, 2,
        0, 2, 3
    };

    GLuint vbo, ebo;
    glGenBuffers_fp(1, &vbo);
    glBindBuffer_fp(GL_ARRAY_BUFFER, vbo);
    glBufferData_fp(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    glGenBuffers_fp(1, &ebo);
    glBindBuffer_fp(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData_fp(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

    /* Procedural checkerboard texture (8x8) */
    #define TEX_SIZE 8
    unsigned char pixels[TEX_SIZE * TEX_SIZE * 3];
    for (int row = 0; row < TEX_SIZE; row++) {
        for (int col = 0; col < TEX_SIZE; col++) {
            unsigned char val = ((row ^ col) & 1) ? 255 : 0;
            int idx = (row * TEX_SIZE + col) * 3;
            pixels[idx + 0] = val;
            pixels[idx + 1] = val;
            pixels[idx + 2] = val;
        }
    }

    GLuint tex;
    glGenTextures(1, &tex);
    glActiveTexture_fp(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, TEX_SIZE, TEX_SIZE, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, pixels);

    glClearColor(0.2f, 0.2f, 0.2f, 1.0f);

    int running = 1;
    while (running) {
        while (XPending(dpy)) {
            XEvent ev; XNextEvent(dpy, &ev);
            if (ev.type == KeyPress) { KeySym ks = XLookupKeysym(&ev.xkey, 0); if (ks == XK_q || ks == XK_Escape) running = 0; }
            else if (ev.type == ClientMessage && (Atom)ev.xclient.data.l[0] == wm_delete) running = 0;
        }

        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram_fp(prog);
        glActiveTexture_fp(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);

        glBindBuffer_fp(GL_ARRAY_BUFFER, vbo);
        glVertexAttribPointer_fp(0, 3, GL_FLOAT, GL_FALSE, 5*sizeof(float), (void*)0);
        glEnableVertexAttribArray_fp(0);
        glVertexAttribPointer_fp(1, 2, GL_FLOAT, GL_FALSE, 5*sizeof(float), (void*)(3*sizeof(float)));
        glEnableVertexAttribArray_fp(1);

        glBindBuffer_fp(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (void*)0);

        glDisableVertexAttribArray_fp(0);
        glDisableVertexAttribArray_fp(1);
        glXSwapBuffers(dpy, win);
    }

    glDeleteTextures(1, &tex);
    glDeleteBuffers_fp(1, &ebo);
    glDeleteBuffers_fp(1, &vbo);
    glDeleteProgram_fp(prog);
    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    return 0;
}
