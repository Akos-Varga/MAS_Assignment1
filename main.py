import irsim

# TRAIN
env = irsim.make("grid_train.yaml")
env.load_behavior("custom_learn_and_test")

for _ in range(100):
    env.step()
    env.render(0.01)

env.end()

# TEST
env = irsim.make("grid_test.yaml")
env.load_behavior("custom_learn_and_test")

for _ in range(10):
    env.step()
    env.render(0.4)

env.end()
