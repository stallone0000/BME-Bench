#include <unistd.h>
#include <cstdint>
#include <initializer_list>
struct Compare {unsigned arg; int op; uint64_t mask,value;};
extern "C" {
void* seccomp_init(uint32_t);
int seccomp_rule_add(void*,uint32_t,int,unsigned,...);
int seccomp_syscall_resolve_name(const char*);
int seccomp_load(void*);
}
__attribute__((constructor(101))) static void restrict_run(){
  auto ctx=seccomp_init(0x80000000U);
  if(!ctx) _exit(125);
  for(auto name:{"read","write","readv","writev","close","fstat","newfstatat",
      "lseek","ioctl","mmap","munmap","mremap","mprotect","madvise","brk",
      "clock_gettime","gettimeofday","getrandom","getpid","gettid","getrusage",
      "futex","set_robust_list","rseq","getcpu","clock_nanosleep","nanosleep","rt_sigaction","rt_sigprocmask","rt_sigreturn","sigaltstack",
      "sched_getaffinity","sched_yield","exit_group","exit","prlimit64","restart_syscall"}){
    int n=seccomp_syscall_resolve_name(name);
    if(n>=0 && seccomp_rule_add(ctx,0x7fff0000U,n,0)) _exit(125);
  }
  // Permit pthread creation only. Let libc fall back from clone3.
  if(seccomp_rule_add(ctx,0x00050026U,seccomp_syscall_resolve_name("clone3"),0) ||
     seccomp_rule_add(ctx,0x7fff0000U,seccomp_syscall_resolve_name("clone"),1,Compare{0,7,0x10000,0x10000})) _exit(125);
  if(seccomp_load(ctx)) _exit(125);
}
