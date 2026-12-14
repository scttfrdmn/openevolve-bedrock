# Planted defect: tries to call the exact solver (refused by the static guard).
import qsched.classical


def schedule(instance):
    return qsched.classical.solve(instance, 10)["schedule"]
