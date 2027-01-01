#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
/* the port this process listens on (csrc/host_shim.c) */
int host_udp_port(void);
