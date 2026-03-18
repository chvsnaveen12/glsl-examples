MESA_BUILD = /home/chvsnaveen12/gfxexp/mesa-strip/build/src/gallium/targets/libgl-xlib
CC = gcc
CFLAGS = -Wall -g
LDFLAGS = -L$(MESA_BUILD) -lGL -lX11 -lm

EXAMPLES = 01_red_triangle 02_colored_triangle 03_uniforms 04_textured_quad 05_lighting 06_two_shaders 07_mini_game

all: $(EXAMPLES)

%: %.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

run-%: %
	LD_LIBRARY_PATH=$(MESA_BUILD) LIBGL_ALWAYS_SOFTWARE=true ./$<

clean:
	rm -f $(EXAMPLES)

.PHONY: all clean
