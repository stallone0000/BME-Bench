function U = bridge(path)
    target = [tempname(),'.mat'];
    unwind_protect
        assert(system(sprintf('python3 -B restore.py "%s" "%s"',path,target)) == 0);
        U = load(target).U;
    unwind_protect_cleanup
        if exist(target,'file'), unlink(target); end
    end_unwind_protect
end
