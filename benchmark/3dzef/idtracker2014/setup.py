"""Sets up the original idTracker (Pérez-Escudero et al., Nature Methods 2014; Beta branch of
github.com/idTracker/idTracker) to run in batch mode under GNU Octave, for comparison on 3D-ZeF.

idTracker is free for non-commercial use only, so it is downloaded rather than included here. This script clones it,
converts the sources to UTF-8, makes the few changes needed for Octave without a display, and compiles its two MEX files.
Requires git, GNU Octave (with mkoctfile) and the Octave image package (pkg install -forge image).

Usage: python setup.py TARGET_DIR
"""
import glob, os, re, shutil, subprocess, sys

target = os.path.abspath(sys.argv[1])
repo, work = os.path.join(target, "repo"), os.path.join(target, "work")
if not os.path.exists(repo):
    subprocess.run(["git", "clone", "-q", "-b", "Beta", "https://github.com/idTracker/idTracker.git", repo], check=True)
subprocess.run(["git", "-C", repo, "checkout", "-q", "ca308d1"], check=True)  # the version tested here
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
for f in glob.glob(os.path.join(repo, "src", "*")):
    name = os.path.basename(f)
    if name.endswith((".m", ".c")):
        text = open(f, encoding="latin-1").read().replace("\r", "")
        open(os.path.join(work, name), "w").write(text)


def patch(name, function):
    path = os.path.join(work, name)
    text = open(path).read()
    new = function(text)
    assert new != text, f"patch of {name} did not apply"
    open(path, "w").write(new)


# Video files are read by the mmreader/read shims (raw grayscale video); no waitbar.
def loader(s):
    s = s.replace("h=waitbar(0,'Reading video files','Name','Loading video');\nhw=findobj(h,'Type','Patch');\n"
                  "set(hw,'EdgeColor',[.5 .5 .7],'FaceColor',[.5 .5 .7]) % changes the color of the waitbar", "h=[]; % Octave port: no waitbar")
    s = s.replace("if ishandle(h)", "if true").replace("close(h)", "% close(h)")
    return re.sub(r"get\(datosegm\.obj\{([^}]*)\},'(\w+)'\)", r"datosegm.obj{\1}.\2", s)


patch("directorio2datosegm.m", loader)
# Without the GUI panel (h_panel=[]), skip its progress bars.
for path in glob.glob(os.path.join(work, "*.m")):
    name = os.path.basename(path)
    if name != "panel_identitracking.m" and re.search(r"^\s*set\(h_panel\.", open(path).read(), flags=re.M):
        patch(name, lambda s: re.sub(r"^(\s*)(set\(h_panel\.[^\n]*?)(;?)\s*$", r"\1if ~isempty(h_panel), \2; end", s, flags=re.M))
patch("idTracker.m", lambda s: s.replace("        getReport(me)", "        rethrow(me) % Octave port"))
# MEX files: math.h for fabs (abs of a double truncated to int, which floor() makes equivalent), and 64-bit mwSize
# dimensions without reading past the number of dimensions.
patch("sumaelementosplus3.c", lambda s: s.replace('#include "stdio.h"', '#include "stdio.h"\n#include <math.h> /* Octave port */')
      .replace("abs(", "fabs(").replace("ffabs(", "fabs("))
patch("comparamapas_mex.c", lambda s: s.replace("int *tam, n_elems", "const mwSize *tam; mwSize ndims_ref; int n_elems")
      .replace("  tam = mxGetDimensions(prhs[0]);\n  n_elems=tam[0]*tam[1]*tam[2];",
               "  tam = mxGetDimensions(prhs[0]);\n  n_elems = mxGetNumberOfDimensions(prhs[0]) > 2 ? tam[0]*tam[1]*tam[2] : tam[0]*tam[1]; /* Octave port */")
      .replace("  tam = mxGetDimensions(prhs[1]);\n  n_framesref=tam[3];",
               "  tam = mxGetDimensions(prhs[1]);\n  ndims_ref = mxGetNumberOfDimensions(prhs[1]); /* Octave port */\n"
               "  n_framesref = ndims_ref > 3 ? tam[3] : 1;"))
for mex in ("comparamapas_mex", "sumaelementosplus3"):
    subprocess.run(["mkoctfile", "--mex", "-O3", f"{mex}.c", "-o", f"{mex}.mex"], cwd=work, check=True, stderr=subprocess.DEVNULL)
print("idTracker ready in", work)
