#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#define DENY(n) BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,__NR_##n,0,1), BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS)
static void restrict_io(){
  sock_filter rules[]={
    BPF_STMT(BPF_LD|BPF_W|BPF_ABS,0),
    DENY(openat), DENY(openat2), DENY(execve), DENY(execveat), DENY(socket),
    DENY(ptrace), DENY(process_vm_writev), DENY(io_uring_setup),
    DENY(unlinkat), DENY(renameat2), DENY(setsid), DENY(setpgid),
#ifdef __NR_open
    DENY(open), DENY(creat), DENY(fork), DENY(vfork),
#endif
    BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,__NR_clone3,0,1),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|ENOSYS),
    BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,__NR_clone,0,3),
    BPF_STMT(BPF_LD|BPF_W|BPF_ABS,16),
    BPF_JUMP(BPF_JMP|BPF_JSET|BPF_K,0x10000,1,0),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)
  };
  sock_fprog program{static_cast<unsigned short>(sizeof rules/sizeof *rules),rules};
  if(prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)||prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&program)) _exit(125);
}
__attribute__((section(".preinit_array"),used)) static auto init_guard=&restrict_io;
