CFLAGS=-Wall -Wextra

all: libbolt.so

bolt.o: bolt.c
	gcc $(CFLAGS) -c -fpic bolt.c

libbolt.so: bolt.o
	gcc -shared -o libbolt.so bolt.o

clean:
	rm libbolt.so bolt.o