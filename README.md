# Circular Resource Productivity and Adaptive Capacity Allocation

This repository contains the System Dynamics models, simulation outputs, and Python analysis scripts supporting the research study **“When Does Agent-Inspired Adaptive Capacity Allocation Improve Circular Resource Productivity?”**

The study examines how adaptive labor allocation between maintenance and recovery affects circular resource productivity under operational uncertainty.

## Repository Structure

**MODEL/**
- Causal Loop Diagram (CLD)
- Stock–Flow Diagram (SFD)
- Vensim model files (`.mdl`)

**RUN-RESULTS/**
- **5.1:** Baseline policy comparison and mechanism ablation
- **5.2:** Policy robustness under uncertainty
- **5.3:** Scenario discovery
- **5.4:** Sensitivity analysis and parameter interactions
- **5.5:** Fixed-policy benchmarks and time-horizon checks

The repository includes simulation configurations, analysis scripts, numerical results, and supporting figures.

## Tools

- Vensim — System Dynamics modeling and simulation
- Python — Data analysis, statistical evaluation, and visualization

**Note:** The adaptive policy is a forecast-guided, agent-inspired decision mechanism implemented in Vensim, not a separately trained autonomous AI agent.
