#include "grid/multigrid.h"
#include "navier-stokes/centered.h"
uf.n[top] = 0.;
uf.n[bottom] = 0.;
int main() { periodic (right); N = 32; DT = 0.4/N; TOLERANCE = 1e-6; run(); }
event init (t = 0) {
  foreach() { u.x[] = sin(2.*pi*x)*sin(pi*y); u.y[] = cos(2.*pi*x)*sq(sin(pi*y)); }
}
static void walls (const char * tag) {
  double m = 0.;
  foreach_face(y, serial)
    if (y < Delta/2. || y > 1. - Delta/2.)
      if (fabs(uf.y[]) > m) m = fabs(uf.y[]);
  fprintf (stderr, "  %s max|uf.n| on walls %.3e", tag, m);
}
event diag (i++; i <= 6) {
  fprintf (stderr, "i %d dt %g iters mgp %d mgpf %d", i, dt, mgp.i, mgpf.i);
  walls ("after step");
  if (i == 5) { prediction(); walls ("after prediction"); mgpf = project (uf, pf, alpha, dt/2., mgpf.nrelax);
    walls ("after half projection"); fprintf (stderr, " (mgpf.i %d)", mgpf.i); }
  fprintf (stderr, "\n");
}
