# verl integration boundary

Pinned upstream: `769b3e600203af5257caad7b7cdb4588b75e4e2e`.

No upstream patch is currently required. `fisk.verl_engine.FISKEngine` subclasses the pinned
`verl.workers.engine.fsdp.transformer_impl.FSDPEngine`, reuses its model construction,
FSDP2 wrapping and optimizer step, and adds the projected acceptance boundary. The
FISK Ray controller owns routing and uses synchronous vLLM workers. It does not claim
to run verl's stock PPO controller unchanged.

Version checks reject unknown commits. If future upstream changes require a patch,
store its unified diff here and update the pin, source review and compatibility notes
together. Do not edit an installed verl package without recording that change.

This integration has been written but has not been executed or tested.
