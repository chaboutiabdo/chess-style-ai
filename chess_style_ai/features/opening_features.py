"""Group H: opening choices. Kept as a SEPARATE group, excluded from the default
model inputs, so we can test whether the model learns style or just memorizes
repertoires (compare a model with and without this group)."""


def features(ctx):
    sans = [r["move_san"] for r in ctx.rows]
    return {"first_move": sans[0] if sans else None, "first4": " ".join(sans[:4])}
