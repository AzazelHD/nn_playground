# nn_playground

A browser-based neural network playground for learning how neural networks work from the ground up.

You define a small network topology — one input neuron, one output neuron, and an optional hidden layer with up to three neurons. You pick an activation function (sigmoid, tanh, or ReLU), enter your own numeric input/target training pairs, and then train the network one epoch at a time. The canvas draws the network live, showing weights and biases on every connection. A metrics chart tracks loss over time so you can see the network actually learning.

The goal is to make the internals visible and hands-on — forward pass, backpropagation, gradient descent — so you can watch what changes as you tweak the topology, learning rate, or training data.
