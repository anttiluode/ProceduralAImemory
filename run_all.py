"""The whole of ProceduralAImemory, one command:

    python run_all.py            compiler (three protections, LoRA control) then procedures (registers, compositions,
                                 iterated next, counting, compiled next), all into one runs/<time>/ folder
    python run_all.py --tiny     random tiny model, plumbing only
"""
import os
import sys

import compiler
import procedures


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    tiny = "--tiny" in argv
    folder = compiler.main(argv)
    extra = ["--tiny"] if tiny else []
    procedures.main(extra + ["--library", os.path.join(folder, "library.npz")])


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
