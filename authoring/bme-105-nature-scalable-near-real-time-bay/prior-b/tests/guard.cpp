#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stddef.h>
#include <linux/sched.h>
#include <errno.h>
#define OK(n) BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, SYS_##n,0,1), BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)
static void guard(){
  sock_filter rules[] = {
    BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(seccomp_data,nr)),
    OK(read), OK(write), OK(readv), OK(writev), OK(close), OK(lseek), OK(fstat),
    OK(newfstatat), OK(ioctl), OK(brk), OK(mmap), OK(munmap), OK(mremap),
    OK(mprotect), OK(madvise), OK(futex), OK(clock_gettime), OK(gettimeofday),
    OK(getrusage), OK(getrandom), OK(getpid), OK(gettid), OK(sched_getaffinity),
    OK(rt_sigaction), OK(rt_sigprocmask), OK(rt_sigreturn), OK(tgkill),
    OK(rseq), OK(set_robust_list), OK(sched_yield), OK(nanosleep), OK(clock_nanosleep),
    BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone3,0,1),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|ENOSYS),
    BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone,0,3),
    BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(seccomp_data,args[0])),
    BPF_JUMP(BPF_JMP|BPF_JSET|BPF_K,CLONE_THREAD,0,1),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW),
    OK(exit_group), OK(exit),
    BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS)
  };
  sock_fprog prog{sizeof(rules)/sizeof(*rules),rules};
  if(prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)||prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&prog)) _exit(125);
}
__attribute__((section(".preinit_array"),used)) static void (*init_guard)()=guard;
