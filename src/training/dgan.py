"""DGAN (DoppelGANger) model — high-level interface for training and generation.

This module implements the ``DGAN`` class which encapsulates the full
workflow:

1. Accept raw numpy or DataFrame data.
2. Automatically infer output metadata and transform data.
3. Build generator and discriminator networks.
4. Train with the WGAN-GP objective.
5. Generate synthetic examples and inverse-transform back to the original
   data space.

Based on the DoppelGANger paper: https://arxiv.org/abs/1909.13403

Example::

    import numpy as np
    from src.training.dgan import DGAN
    from src.models.config import DGANConfig

    features = np.random.rand(10000, 20, 2)
    attributes = np.random.rand(10000, 3)

    config = DGANConfig(max_sequence_len=20, sample_len=5, batch_size=1000, epochs=10)
    model = DGAN(config)
    model.train_numpy(attributes=attributes, features=features)

    syn_attributes, syn_features = model.generate_numpy(1000)
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.data.dataset import nan_linear_interpolation, validation_check
from src.data.transformations import (
    create_additional_attribute_outputs,
    create_outputs_from_data,
    inverse_transform_attributes,
    inverse_transform_features,
    Output,
    transform_attributes,
    transform_features,
)
from src.models.config import DGANConfig, OutputType
from src.models.networks import Discriminator, Generator
from src.utils.errors import DataError, InternalError, ParameterError
from src.utils.structures import ProgressInfo

logger = logging.getLogger(__name__)

AttributeFeaturePair = Tuple[Optional[np.ndarray], list[np.ndarray]]
NumpyArrayTriple = Tuple[np.ndarray, np.ndarray, np.ndarray]


class DGAN:
    """DoppelGANger model for synthetic time series generation.

    Args:
        config: ``DGANConfig`` with all model/training hyper-parameters.
        attribute_outputs: Pre-built output metadata for attributes (advanced).
        feature_outputs: Pre-built output metadata for features (advanced).
    """

    def __init__(
        self,
        config: DGANConfig,
        attribute_outputs: Optional[List[Output]] = None,
        feature_outputs: Optional[List[Output]] = None,
    ):
        self.config = config
        self.is_built = False

        if config.max_sequence_len % config.sample_len != 0:
            raise ParameterError(
                f"max_sequence_len={config.max_sequence_len} must be divisible "
                f"by sample_len={config.sample_len}"
            )

        if feature_outputs is not None and attribute_outputs is not None:
            self._build(attribute_outputs, feature_outputs)
        elif feature_outputs is not None or attribute_outputs is not None:
            raise InternalError(
                "feature_outputs and attribute_outputs must both be given or both be None"
            )

    # ------------------------------------------------------------------
    # Public training interface
    # ------------------------------------------------------------------

    def train_numpy(
        self,
        features: Union[np.ndarray, list[np.ndarray]],
        feature_types: Optional[List[OutputType]] = None,
        attributes: Optional[np.ndarray] = None,
        attribute_types: Optional[List[OutputType]] = None,
        progress_callback: Optional[Callable[[ProgressInfo], None]] = None,
    ) -> None:
        """Train DGAN on numpy data.

        Args:
            features: 3-d array ``(n_examples, seq_len, n_features)`` **or**
                list of 2-d arrays for variable-length sequences.
            feature_types: ``OutputType`` per feature column (auto-detected if
                ``None``).
            attributes: 2-d array ``(n_examples, n_attributes)`` or ``None``.
            attribute_types: ``OutputType`` per attribute column.
            progress_callback: Called after every batch with a
                ``ProgressInfo`` instance.
        """
        if isinstance(features, np.ndarray):
            features = [seq for seq in features]

        logger.info(
            "features: %d sequences, first shape=%s",
            len(features), features[0].shape,
        )
        if attributes is not None:
            logger.info("attributes shape=%s", attributes.shape)
            if attributes.shape[0] != len(features):
                raise InternalError(
                    "attributes and features must have the same number of examples"
                )

        # ---- Auto-detect types ----
        if attributes is not None and attribute_types is None:
            attribute_types = []
            for i in range(attributes.shape[1]):
                try:
                    attributes[:, i].astype("float")
                    attribute_types.append(OutputType.CONTINUOUS)
                except ValueError:
                    attribute_types.append(OutputType.DISCRETE)

        if feature_types is None:
            feature_types = []
            for i in range(features[0].shape[1]):
                try:
                    for seq in features:
                        seq[:, i].astype("float")
                    feature_types.append(OutputType.CONTINUOUS)
                except ValueError:
                    feature_types.append(OutputType.DISCRETE)

        # ---- Build model if needed ----
        if not self.is_built:
            logger.info("Inferring output metadata from data")
            attribute_outputs, feature_outputs = create_outputs_from_data(
                attributes, features, attribute_types, feature_types,
                normalization=self.config.normalization,
                apply_feature_scaling=self.config.apply_feature_scaling,
                apply_example_scaling=self.config.apply_example_scaling,
            )
            logger.info("Building DGAN networks")
            self._build(attribute_outputs, feature_outputs)

        # ---- Handle NaNs in continuous features ----
        continuous_ind = [
            i for i, o in enumerate(self.feature_outputs)
            if o.__class__.__name__ == "ContinuousOutput"
        ]
        if continuous_ind:
            valid = validation_check(features, continuous_ind)
            features = [s for v, s in zip(valid, features) if v]
            if attributes is not None:
                attributes = attributes[valid]
            nan_linear_interpolation(features, continuous_ind)

        # ---- Transform ----
        logger.info("Transforming features")
        internal_features, internal_additional_attributes = transform_features(
            features, self.feature_outputs, self.config.max_sequence_len,
        )
        if internal_additional_attributes is None:
            internal_additional_attributes = np.full(
                (internal_features.shape[0], 1), np.nan, dtype=np.float32
            )

        logger.info("Transforming attributes")
        if attributes is not None and self.attribute_outputs:
            internal_attributes = transform_attributes(attributes, self.attribute_outputs)
        else:
            internal_attributes = np.full(
                (internal_features.shape[0], 1), np.nan, dtype=np.float32
            )

        # ---- Create dataset and train ----
        dataset = TensorDataset(
            torch.Tensor(internal_attributes),
            torch.Tensor(internal_additional_attributes),
            torch.Tensor(internal_features),
        )
        logger.info("Starting WGAN-GP training loop")
        self._train(dataset, progress_callback=progress_callback)

    # ------------------------------------------------------------------
    # Public generation interface
    # ------------------------------------------------------------------

    def generate_numpy(
        self,
        n: Optional[int] = None,
        attribute_noise: Optional[torch.Tensor] = None,
        feature_noise: Optional[torch.Tensor] = None,
    ) -> AttributeFeaturePair:
        """Generate synthetic data.

        Args:
            n: Number of examples to generate.
            attribute_noise: Custom attribute noise tensor (advanced).
            feature_noise: Custom feature noise tensor (advanced).

        Returns:
            ``(attributes, features)`` — attributes may be ``None``.
        """
        if not self.is_built:
            raise InternalError("Model must be trained before generating.")

        if n is not None:
            num_batches = (n + self.config.batch_size - 1) // self.config.batch_size
            batches = []
            for _ in range(num_batches):
                batches.append(self._generate(
                    self.attribute_noise_func(self.config.batch_size),
                    self.feature_noise_func(self.config.batch_size),
                ))
            internal_data = tuple(
                np.concatenate(d, axis=0) if not (np.array(d) == None).any() else None  # noqa: E711
                for d in zip(*batches)
            )
        else:
            if attribute_noise is None or feature_noise is None:
                raise InternalError(
                    "Provide either n or both attribute_noise and feature_noise"
                )
            attribute_noise = attribute_noise.to(self.device, non_blocking=True)
            feature_noise = feature_noise.to(self.device, non_blocking=True)
            internal_data = self._generate(attribute_noise, feature_noise)

        int_attr, int_add_attr, int_feat = internal_data

        attributes = None
        if int_attr is not None and self.attribute_outputs:
            attributes = inverse_transform_attributes(int_attr, self.attribute_outputs)

        if int_feat is None:
            raise InternalError("Generator returned None features")

        features_arr = inverse_transform_features(
            int_feat, self.feature_outputs,
            additional_attributes=int_add_attr,
        )
        features_list = [seq for seq in features_arr]

        if n is not None:
            features_list = features_list[:n]
            if attributes is not None:
                attributes = attributes[:n]

        return attributes, features_list

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, file_name: str, **kwargs) -> None:
        """Save the trained model to a file.

        Args:
            file_name: Destination path (e.g. ``model.pt``).
        """
        state = {
            "config": self.config.to_dict(),
            "attribute_outputs": self.attribute_outputs,
            "feature_outputs": self.feature_outputs,
            "generator_state_dict": self.generator.state_dict(),
            "feature_discriminator_state_dict": self.feature_discriminator.state_dict(),
        }
        if self.attribute_discriminator is not None:
            state["attribute_discriminator_state_dict"] = (
                self.attribute_discriminator.state_dict()
            )
        torch.save(state, file_name, **kwargs)
        logger.info("Model saved to %s", file_name)

    @classmethod
    def load(cls, file_name: str, **kwargs) -> DGAN:
        """Load a previously saved DGAN model.

        Args:
            file_name: Path to saved model file.
            kwargs: Extra args for ``torch.load`` (e.g.
                ``map_location=torch.device('cpu')``).

        Returns:
            Restored ``DGAN`` instance.
        """
        state = torch.load(file_name, **kwargs)
        config = DGANConfig(**state["config"])
        model = cls(config)
        model._build(state["attribute_outputs"], state["feature_outputs"])
        model.generator.load_state_dict(state["generator_state_dict"])
        model.feature_discriminator.load_state_dict(
            state["feature_discriminator_state_dict"]
        )
        if "attribute_discriminator_state_dict" in state:
            if model.attribute_discriminator is None:
                raise InternalError("Unexpected attribute discriminator in saved state")
            model.attribute_discriminator.load_state_dict(
                state["attribute_discriminator_state_dict"]
            )
        logger.info("Model loaded from %s", file_name)
        return model

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build(
        self,
        attribute_outputs: Optional[List[Output]],
        feature_outputs: List[Output],
    ) -> None:
        """Construct generator + discriminator networks."""
        self.EPS = 1e-8
        self.attribute_outputs = attribute_outputs
        self.additional_attribute_outputs = create_additional_attribute_outputs(
            feature_outputs
        )
        self.feature_outputs = feature_outputs

        self.device = (
            "cuda" if self.config.cuda and torch.cuda.is_available() else "cpu"
        )

        self.generator = Generator(
            attribute_outputs,
            self.additional_attribute_outputs,
            feature_outputs,
            self.config.max_sequence_len,
            self.config.sample_len,
            self.config.attribute_noise_dim,
            self.config.feature_noise_dim,
            self.config.attribute_num_units,
            self.config.attribute_num_layers,
            self.config.feature_num_units,
            self.config.feature_num_layers,
        )
        self.generator.to(self.device, non_blocking=True)

        if self.attribute_outputs is None:
            self.attribute_outputs = []
        attr_dim = sum(o.dim for o in self.attribute_outputs)

        if not self.additional_attribute_outputs:
            self.additional_attribute_outputs = []
        add_attr_dim = sum(o.dim for o in self.additional_attribute_outputs)
        feat_dim = sum(o.dim for o in feature_outputs)

        self.feature_discriminator = Discriminator(
            attr_dim + add_attr_dim + self.config.max_sequence_len * feat_dim,
            num_layers=5, num_units=200,
        )
        self.feature_discriminator.to(self.device, non_blocking=True)

        self.attribute_discriminator = None
        if not self.additional_attribute_outputs and not self.attribute_outputs:
            self.config.use_attribute_discriminator = False
        if self.config.use_attribute_discriminator:
            self.attribute_discriminator = Discriminator(
                attr_dim + add_attr_dim, num_layers=5, num_units=200,
            )
            self.attribute_discriminator.to(self.device, non_blocking=True)

        self.attribute_noise_func = lambda bs: torch.randn(
            bs, self.config.attribute_noise_dim, device=self.device,
        )
        self.feature_noise_func = lambda bs: torch.randn(
            bs,
            self.config.max_sequence_len // self.config.sample_len,
            self.config.feature_noise_dim,
            device=self.device,
        )

        if self.config.forget_bias:
            def init_weights(m):
                if "LSTM" in str(m.__class__):
                    for name, param in m.named_parameters(recurse=False):
                        if "bias_hh" in name:
                            with torch.no_grad():
                                hs = m.hidden_size
                                a, b = -np.sqrt(1.0 / hs), np.sqrt(1.0 / hs)
                                parts = [
                                    torch.empty(hs).uniform_(a, b),
                                    torch.ones(hs),
                                    torch.empty(hs * 2).uniform_(a, b),
                                ]
                                param.copy_(torch.cat(parts))
            self.generator.apply(init_weights)

        self.is_built = True
        logger.info("Model built — device=%s", self.device)

    def _train(
        self,
        dataset: Dataset,
        progress_callback: Optional[Callable[[ProgressInfo], None]] = None,
    ) -> None:
        """WGAN-GP training loop."""
        if len(dataset) <= 1:
            raise DataError(
                f"DGAN needs ≥2 examples, got {len(dataset)}. "
                "Split a single long sequence into sub-sequences."
            )

        drop_last = len(dataset) % self.config.batch_size == 1
        loader = DataLoader(
            dataset, self.config.batch_size,
            shuffle=True, drop_last=drop_last, pin_memory=True,
        )

        opt_d = torch.optim.Adam(
            self.feature_discriminator.parameters(),
            lr=self.config.discriminator_learning_rate,
            betas=(self.config.discriminator_beta1, 0.999),
        )
        opt_ad = None
        if self.attribute_discriminator is not None:
            opt_ad = torch.optim.Adam(
                self.attribute_discriminator.parameters(),
                lr=self.config.attribute_discriminator_learning_rate,
                betas=(self.config.attribute_discriminator_beta1, 0.999),
            )
        opt_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=self.config.generator_learning_rate,
            betas=(self.config.generator_beta1, 0.999),
        )

        self._set_mode(True)
        scaler = torch.cuda.amp.GradScaler(enabled=self.config.mixed_precision_training)

        for epoch in range(self.config.epochs):
            for batch_idx, real_batch in enumerate(loader):
                bs = real_batch[0].shape[0]

                with torch.cuda.amp.autocast(enabled=self.config.mixed_precision_training):
                    attr_noise = self.attribute_noise_func(bs)
                    feat_noise = self.feature_noise_func(bs)
                    gen_batch = self.generator(attr_noise, feat_noise)
                    real_batch = [x.to(self.device, non_blocking=True) for x in real_batch]

                # ---- Discriminator ----
                for _ in range(self.config.discriminator_rounds):
                    opt_d.zero_grad(set_to_none=self.config.mixed_precision_training)
                    with torch.cuda.amp.autocast(enabled=True):
                        loss = (
                            torch.mean(self._discriminate(gen_batch))
                            - torch.mean(self._discriminate(real_batch))
                            + self.config.gradient_penalty_coef
                            * self._gradient_penalty(gen_batch, real_batch, self._discriminate)
                        )
                    scaler.scale(loss).backward(retain_graph=True)
                    scaler.step(opt_d)
                    scaler.update()

                    if opt_ad is not None:
                        opt_ad.zero_grad(set_to_none=False)
                        with torch.cuda.amp.autocast(enabled=self.config.mixed_precision_training):
                            attr_loss = (
                                torch.mean(self._discriminate_attributes(gen_batch[:-1]))
                                - torch.mean(self._discriminate_attributes(real_batch[:-1]))
                                + self.config.attribute_gradient_penalty_coef
                                * self._gradient_penalty(
                                    gen_batch[:-1], real_batch[:-1],
                                    self._discriminate_attributes,
                                )
                            )
                        scaler.scale(attr_loss).backward(retain_graph=True)
                        scaler.step(opt_ad)
                        scaler.update()

                # ---- Generator ----
                for _ in range(self.config.generator_rounds):
                    opt_g.zero_grad(set_to_none=False)
                    with torch.cuda.amp.autocast(enabled=self.config.mixed_precision_training):
                        g_loss = -torch.mean(self._discriminate(gen_batch))
                        if self.attribute_discriminator:
                            g_loss += self.config.attribute_loss_coef * -torch.mean(
                                self._discriminate_attributes(gen_batch[:-1])
                            )
                    scaler.scale(g_loss).backward()
                    scaler.step(opt_g)
                    scaler.update()

                if progress_callback is not None:
                    progress_callback(ProgressInfo(
                        epoch=epoch, total_epochs=self.config.epochs,
                        batch=batch_idx, total_batches=len(loader),
                    ))

            if (epoch + 1) % max(1, self.config.epochs // 10) == 0:
                logger.info("Epoch %d / %d", epoch + 1, self.config.epochs)

    def _generate(
        self, attr_noise: torch.Tensor, feat_noise: torch.Tensor,
    ) -> NumpyArrayTriple:
        self._set_mode(False)
        batch = self.generator(attr_noise, feat_noise)
        return tuple(t.cpu().detach().numpy() for t in batch)

    def _discriminate(self, batch) -> torch.Tensor:
        parts = [t for t in batch if not torch.isnan(t).any()]
        parts[-1] = parts[-1].reshape(parts[-1].shape[0], -1)
        return self.feature_discriminator(torch.cat(parts, dim=1))

    def _discriminate_attributes(self, batch) -> torch.Tensor:
        parts = [t for t in batch if not torch.isnan(t).any()]
        if not self.attribute_discriminator:
            raise InternalError("No attribute discriminator configured")
        return self.attribute_discriminator(torch.cat(parts, dim=1))

    def _gradient_penalty(self, gen_batch, real_batch, disc_fn) -> torch.Tensor:
        gen_clean = [t for t in gen_batch if not torch.isnan(t).any()]
        real_clean = [t for t in real_batch if not torch.isnan(t).any()]
        alpha = torch.rand(gen_clean[0].shape[0], device=self.device)

        interp = [self._interp(g, r, alpha).requires_grad_(True)
                   for g, r in zip(gen_clean, real_clean)]
        output = disc_fn(interp)
        grads = torch.autograd.grad(
            output, interp,
            grad_outputs=torch.ones(output.shape, device=self.device),
            retain_graph=True, create_graph=True,
        )
        sq = [torch.sum(torch.square(g.view(g.size(0), -1))) for g in grads]
        norm = torch.sqrt(sum(sq) + self.EPS)
        return ((norm - 1.0) ** 2).mean()

    @staticmethod
    def _interp(x1: torch.Tensor, x2: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        diff = x2 - x1
        dims = [1] * len(diff.shape)
        dims[0] = -1
        return x1 + alpha.reshape(dims).expand(diff.shape) * diff

    def _set_mode(self, training: bool) -> None:
        self.generator.train(training)
        self.feature_discriminator.train(training)
        if self.attribute_discriminator:
            self.attribute_discriminator.train(training)
