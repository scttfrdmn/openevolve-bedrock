# Planted defect: everything starts at 0 on its first engine (overlaps; ignores precedence).
def schedule(instance):
    return {op["name"]: [0, next(iter(op["dur"]))] for op in instance["ops"]}
