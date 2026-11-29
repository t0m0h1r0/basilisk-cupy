/* 監修：二層 Poiseuille（ρ 1 / 1e-3、x 周期、粘着壁、体積あたり一様な力 1、N = 16、DT = 0.5/N）を 4 ステップ流し、
   max|u_x| と粘性の多重格子の反復を出す。引数：界面のずれ（セル）、mu1、mu2。usage: ./pois_visc 0.5 1 1 */
#include "grid/multigrid.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
face vector av[];
u.t[bottom] = dirichlet(0); u.t[top] = dirichlet(0);
double OFF = 0.5, M1 = 1., M2 = 1.;
int main (int argc, char * argv[]) {
  if (argc > 1) OFF = atof (argv[1]);
  if (argc > 2) M1 = atof (argv[2]);
  if (argc > 3) M2 = atof (argv[3]);
  periodic (right); init_grid (16);
  rho1 = 1.; rho2 = 1e-3; mu1 = M1; mu2 = M2; TOLERANCE = 1e-10; DT = 0.5/16;
  run();
}
event init (t = 0) {
  a = av;
  double h = 1./16;
  foreach() f[] = clamp ((0.5 + OFF*h - (y - Delta/2.))/Delta, 0., 1.);
}
event acceleration (i++) {
  foreach_face(x) av.x[] = alpha.x[]/(fm.x[] + SEPS);
  foreach_face(y) av.y[] = 0.;
}
event mon (i++) {
  double v = 0.; foreach (reduction(max:v)) v = max (v, fabs (u.x[]));
  fprintf (stderr, "off %g mu %g %g step %d: max|u_x| %.2e visc iter %d resa %.1e\n", OFF, M1, M2, i, v, mgu.i, mgu.resa);
  if (i >= 4 || v > 1e3) exit (0);
}
event stop (i = 6) {
}
