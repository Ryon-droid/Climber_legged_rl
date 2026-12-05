CC ?= cc
CFLAGS ?= -std=c99 -Wall -Wextra -O2
INC = -Istub -I..
DEPS = ../rl_controller_task.c \
       ../../reference/dual_policy_controller.c \
       ../../reference/generated/deployment_assets.c

check: port_test
	./port_test

port_test: test_port.c $(DEPS)
	$(CC) $(CFLAGS) $(INC) -o $@ test_port.c $(DEPS) -lm

clean:
	rm -f port_test

.PHONY: check clean
