import torch
import torch.nn as nn


def build_model(input_shape):
    """
    PyTorch equivalent of the original Keras DL model.

    Architecture (identical to original DL_Model.py):
        Dense(40) + ReLU + BatchNorm + Dropout(0.5)
        Dense(30) + ReLU + BatchNorm + Dropout(0.5)
        Dense(20) + ReLU + BatchNorm + Dropout(0.5)
        Dense(10) + ReLU + BatchNorm + Dropout(0.5)
        Dense(1)  + Linear

    Weight initialisation: RandomNormal(mean=0, std=0.008) on all
    dense layers — matches Keras RandomNormal(stddev=0.008).

    Parameters
    ----------
    input_shape : int
        Number of input features (145 for this dataset).

    Returns
    -------
    torch.nn.Sequential
    """

    def make_block(in_features, out_features):
        linear = nn.Linear(in_features, out_features)
        nn.init.normal_(linear.weight, mean=0.0, std=0.008)
        nn.init.normal_(linear.bias,   mean=0.0, std=0.008)
        return nn.Sequential(
            linear,
            nn.ReLU(),
            nn.BatchNorm1d(out_features),
            nn.Dropout(p=0.5),
        )

    # Output layer
    output_layer = nn.Linear(10, 1)
    nn.init.normal_(output_layer.weight, mean=0.0, std=0.008)
    nn.init.normal_(output_layer.bias,   mean=0.0, std=0.008)

    model = nn.Sequential(
        make_block(input_shape, 40),
        make_block(40, 30),
        make_block(30, 20),
        make_block(20, 10),
        output_layer,        # linear activation = no activation function
    )

    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total trainable parameters: {total_params:,}')
    return model
