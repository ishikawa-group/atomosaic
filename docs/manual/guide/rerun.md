# Run a recipe again

Every export contains `recipe.json`. It holds the starting structure, all steps, the options and the package versions, so it
needs no other file.

```bash
atomosaic run out/recipe.json -o again
```

The command says whether the structures are identical to the saved ones. In Python:

```python
from atomosaic import Builder, rebuild, rerun

model = Builder.from_file("BaZrO3.cif").repeat(3).substitute("Zr", "Y", count=4).compensate(hydration=0.5)
first = model.generate(3, seed=1)
folder = first.export("out")

again = rerun(folder)
print([a.id == b.id for a, b in zip(first, again)])
```

```text
[True, True, True]
```

`rebuild` gives only the builder. Use it to make more structures or to add rules:

```python
more = rebuild(folder).exclude_neighbors("Y", "Y").generate(5, seed=2)
print(len(more))
```

```text
5
```

- A warning names packages whose version has changed. The structures may then differ.
- A region made with your own Python function cannot be saved. Such a recipe is refused when you run it.
- `fixed`, `rattle_A`, `type_order` and relaxations are not part of the recipe.
