CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Wconversion -Wno-sign-conversion
LDLIBS ?= -lm

all: parity_test

generated/deployment_assets.c: generate_assets.py assets/motion_weights.npz assets/getup_weights.npz
	python3 generate_assets.py \
		--motion-weights assets/motion_weights.npz \
		--motion-interface assets/motion_interface.json \
		--getup-weights assets/getup_weights.npz \
		--getup-interface assets/getup_interface.json \
		--output generated/deployment_assets.c \
		--header generated/deployment_assets.h

parity_test: dual_policy_controller.c generated/deployment_assets.c parity_test.c
	$(CC) $(CFLAGS) -I. -o $@ dual_policy_controller.c generated/deployment_assets.c parity_test.c $(LDLIBS)

check: parity_test
	./parity_test parity_vectors.txt

clean:
	rm -f parity_test

.PHONY: all check clean
