# Federated Learning Simulation using PyTorch and Flower

A distributed machine learning project demonstrating Federated Learning using the Flower framework and PyTorch on the CIFAR-10 dataset.

This project simulates multiple decentralized clients collaboratively training a shared global model without exchanging raw data, showcasing the core principles of privacy-preserving distributed AI systems.

---

## Overview

Traditional machine learning systems centralize user data before training models. Federated Learning enables model training directly on client devices while only sharing model updates with a central server.

This project implements a complete federated learning workflow including:

* Distributed client-server training
* Federated parameter aggregation
* Local client model updates
* Global model synchronization
* Custom federated learning strategy
* CIFAR-10 image classification using PyTorch

---

## Tech Stack

| Technology    | Purpose                      |
| ------------- | ---------------------------- |
| Python        | Core programming language    |
| PyTorch       | Deep learning framework      |
| Flower (FLWR) | Federated learning framework |
| TorchVision   | Dataset and preprocessing    |
| CIFAR-10      | Image classification dataset |

---

## Architecture

```text
          ┌──────────────────┐
          │   Central Server │
          │ Aggregates Model │
          └────────┬─────────┘
                   │
      ┌────────────┼────────────┐
      │            │            │
┌─────▼─────┐ ┌────▼─────┐ ┌────▼─────┐
│ Client 1  │ │ Client 2 │ │ Client 3 │
│ Local ML  │ │ Local ML │ │ Local ML │
└───────────┘ └──────────┘ └──────────┘
```

Each client trains locally on its own partition of data and sends only model parameters to the server for aggregation.

---

## Features

* Federated learning simulation
* Multi-client distributed training
* Custom aggregation strategy
* PyTorch-based neural network training
* CIFAR-10 image classification
* Client-server orchestration
* Local model training and global synchronization
* Modular project structure

---

## Project Structure

```bash
quickstart-pytorch/
│
├── pytorchexample/
│   ├── __init__.py
│   ├── client_app.py
│   ├── server_app.py
│   ├── custom_strategy.py
│   └── task.py
│
├── final_model.pt
├── pyproject.toml
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd quickstart-pytorch
```

Install dependencies:

```bash
pip install flwr torch torchvision
```

---

## Running the Project

### Start the Server

```bash
python server_app.py
```

### Start Clients

Run multiple client instances in separate terminals:

```bash
python client_app.py
```

---

## Dataset

The project uses the CIFAR-10 dataset containing 60,000 labeled images across 10 classes:

* Airplane
* Automobile
* Bird
* Cat
* Deer
* Dog
* Frog
* Horse
* Ship
* Truck

---

## Concepts Demonstrated

* Federated Learning
* Distributed Machine Learning
* Deep Learning
* Client-Server Systems
* Privacy-Preserving AI
* Model Aggregation
* Neural Network Training
* Computer Vision

---

## Learning Outcomes

Through this project, I gained hands-on experience with:

* Federated learning workflows
* Distributed AI system design
* PyTorch model development
* Flower framework integration
* Federated parameter aggregation
* Client-server communication in ML systems
* Large-scale training concepts

---

## Future Improvements

* Secure Aggregation
* Differential Privacy
* Real-device deployment
* Federated averaging optimization
* Performance monitoring dashboard
* Advanced neural network architectures

---

## Author

Sounok Ghosh
