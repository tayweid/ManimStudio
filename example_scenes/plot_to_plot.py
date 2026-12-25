"""One set of data through seven pictures, each turned into the next.

Every dot is a worker, and stays the same worker from the first picture to
the last: TransformPlot matches the parts of two plots by what they stand
for. Run it with

    manimcanvas example_scenes/plot_to_plot.py

and step from cell to cell with the right arrow.
"""

import numpy as np

from manimcanvas import *

# %% Made-up workers. Those with more schooling have been in the job for
# less time, and time in the job pays too.
Scene()
rng = np.random.default_rng(16)
n = 160
educ = rng.uniform(8, 20, n)
tenure = np.clip(24 - 1.1 * educ + rng.normal(0, 4, n), 0, None)
union = rng.choice(["no", "yes"], n, p=[0.6, 0.4])
wage = 2 + 1.5 * educ + 0.9 * tenure + 7 * (union == "yes") + rng.normal(0, 2, n)
workers = {"wage": wage, "educ": educ, "tenure": tenure, "union": union}

look = dict(
    labels={"wage": "Wage", "educ": "Years of schooling", "tenure": "time in the job"},
    width=9, height=5)

data = plot("wage ~ educ", workers, method="none", title="160 workers", **look)
play(FadeIn(data))

# %% The line through them
simple = lm("wage ~ educ", workers)
line = plot(simple, title="A year of schooling and the wage", **look)
play(TransformPlot(data, line))

# %% The same workers, by group
groups = plot("wage ~ educ + union", workers, method="lm",
              title="Union members are paid more", **look)
play(TransformPlot(line, groups))

# %% Back to the raw picture
play(TransformPlot(groups, line))

# %% Each worker moves to where they would be with the average time in the
# job and the average union membership, and the line steepens
full = lm("wage ~ educ + tenure + union", workers)
adjusted = plot(full, "educ", title="With the rest held still", **look)
play(TransformPlot(line, adjusted))

# %% What the model leaves over
left_over = plot(full, "educ", residuals=True, title="What is left over", **look)
play(TransformPlot(adjusted, left_over))

# %% And on its own, against what the model expected
residuals = plot(full, kind="residuals", title="No pattern in it", **look)
play(TransformPlot(left_over, residuals))
