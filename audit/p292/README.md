C audit of PR #292: height axis of position() forced to x (intervention on H-g). One eps = 1e-12, t = 20.
usage (repository root, PYTHONPATH=.): audit/p292/axis.py static | FORM N OFFSET OUT.json [orig]

P0 32 0.0137 orig grows 0.21707688963862254 m20 1.15e-10 True
P0 32 0.0137 forced-x grows 0.4019671249878056 m20 1.81e-09 True
P0 64 0.1171 forced-x does not grow 0.014378571588538348 m20 3.38e-12 True
P0 64 0.0137 forced-x grows 0.2600084759606245 m20 1.59e-10 True
P2 32 0.0137 orig grows 2.1057644616078712 m20 1.26e-01 True
P2 32 0.0137 forced-x grows 1.9150421298059468 m20 8.67e-02 True
P2 64 0.1171 forced-x does not grow 0.022688929029542334 m20 3.43e-12 True
P2 64 0.0137 forced-x does not grow -0.014512514065018575 m20 1.58e-12 True
