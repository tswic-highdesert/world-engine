# Contributing to World Engine

A useful bug report starts with a camera and a seed. Include the command, your commit, OS, GPU, driver, the expected result and what happened. Attach a clean frame for visual bugs. Check logs for private paths before sharing them.

For changes, keep the patch focused. Add a regression test under [tests](tests) when the result is measurable. For a rendering change, capture the same camera, seed, time and quality settings on each side of the patch. Include the images and explain the specific artifact you checked. [Validation examples](WORKFLOW.md)

Keep build products and recordings out of Git. Include the source, creator, license and transformations for new assets. Only submit work you can distribute under the applicable project terms.
