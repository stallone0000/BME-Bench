// Apply before C++ constructors on the ARM64 task image.
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstddef>
namespace {
void restrict_io(){
#define DENY(n) BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, __NR_##n,0,1), BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS)
  sock_filter rules[]={
    BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(seccomp_data,nr)),
    DENY(openat), DENY(openat2), DENY(execve), DENY(execveat), DENY(socket),
    DENY(clone), DENY(clone3), DENY(ptrace), DENY(process_vm_writev),
    DENY(io_uring_setup), DENY(unlinkat), DENY(renameat), DENY(renameat2),
    DENY(mkdirat), DENY(kill), DENY(pidfd_open),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)};
  sock_fprog prog{static_cast<unsigned short>(sizeof rules/sizeof *rules),rules};
  if(prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)||prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&prog)) _exit(125);
}
__attribute__((section(".preinit_array"),used)) void (*init)()=restrict_io;
}
