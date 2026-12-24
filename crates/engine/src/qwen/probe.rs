#![cfg(feature = "pred-probe")]

//! `pred-probe`: capture one token's hyper-connection stream after every prefill layer.

use super::engine::QwenEngine;
use super::geometry::PREFILL_CHUNK;
use crate::device::DeviceBuf;
use anyhow::{Context as _, Result};

pub(super) struct PrefillProbe {
    position: usize,
    layers: Vec<Vec<f32>>,
    attention: Vec<Vec<f32>>,
    moe_input: Vec<Vec<f32>>,
    shared: Vec<Vec<f32>>,
    gated_shared: Vec<Vec<f32>>,
    moe_output: Vec<Vec<f32>>,
    router_probs: Vec<Vec<f32>>,
    router_weights: Vec<Vec<f32>>,
    expert_down: Vec<Vec<f32>>,
    group_input: std::collections::BTreeMap<(usize, u32), Vec<f32>>,
    selected: std::collections::BTreeMap<(usize, u32), u32>,
}

pub(super) struct ProbeChunk<'a> {
    pub stream: &'a DeviceBuf,
    pub base: usize,
    pub tokens: &'a [u32],
    pub hc_stream: usize,
}

pub(super) struct GroupInput<'a> {
    pub layer: usize,
    pub expert: usize,
    pub base: usize,
    pub pairs: &'a [(u32, u32)],
    pub sel_x: &'a DeviceBuf,
    pub hidden: usize,
}

impl PrefillProbe {
    fn new(position: usize) -> Self {
        Self {
            position,
            layers: Vec::new(),
            attention: Vec::new(),
            moe_input: Vec::new(),
            shared: Vec::new(),
            gated_shared: Vec::new(),
            moe_output: Vec::new(),
            router_probs: Vec::new(),
            router_weights: Vec::new(),
            expert_down: Vec::new(),
            group_input: std::collections::BTreeMap::new(),
            selected: std::collections::BTreeMap::new(),
        }
    }

    fn read(&self, chunk: ProbeChunk<'_>) -> Result<Option<Vec<f32>>> {
        let ProbeChunk {
            stream,
            base,
            tokens,
            hc_stream,
        } = chunk;
        if !((base..base + tokens.len()).contains(&self.position)) {
            return Ok(None);
        }
        let bytes = hc_stream * size_of::<f32>();
        let mut raw = Vec::with_capacity(bytes);
        // SAFETY: this token is inside the current chunk, and `stream` has `hc_stream`
        // floats per row. The stage being captured has synchronized its device writes.
        unsafe {
            DeviceBuf::copy_out_raw(
                stream.ptr().add((self.position - base) * bytes),
                bytes,
                &mut raw,
            )?;
        }
        let row = rivoli_core::num::f32s_le(&raw)
            .context("prefill probe row is not f32-aligned")?
            .to_vec();
        Ok(Some(row))
    }

    pub(super) fn capture(&mut self, chunk: ProbeChunk<'_>, stage: ProbeStage) -> Result<()> {
        if let Some(row) = self.read(chunk)? {
            match stage {
                ProbeStage::Layer => self.layers.push(row),
                ProbeStage::Attention => self.attention.push(row),
                ProbeStage::MoeInput => self.moe_input.push(row),
                ProbeStage::Shared => self.shared.push(row),
                ProbeStage::GatedShared => self.gated_shared.push(row),
                ProbeStage::MoeOutput => self.moe_output.push(row),
                ProbeStage::RouterProbs => self.router_probs.push(row),
                ProbeStage::RouterWeights => self.router_weights.push(row),
                ProbeStage::ExpertDown => self.expert_down.push(row),
            }
        }
        Ok(())
    }

    pub(super) fn capture_group_input(&mut self, input: GroupInput<'_>) -> Result<()> {
        let GroupInput {
            layer,
            expert,
            base,
            pairs,
            sel_x,
            hidden,
        } = input;
        let Some((i, (_, _))) = pairs
            .iter()
            .enumerate()
            .find(|(_, (row, _))| *row as usize + base == self.position)
        else {
            return Ok(());
        };
        let bytes = hidden * size_of::<f32>();
        let mut raw = Vec::with_capacity(bytes);
        // SAFETY: the selected row is inside this expert group's gathered activation buffer.
        unsafe {
            DeviceBuf::copy_out_raw(sel_x.ptr().add(i * bytes), bytes, &mut raw)?;
        }
        let row = rivoli_core::num::f32s_le(&raw)
            .context("expert input row is not f32-aligned")?
            .to_vec();
        self.selected.insert((layer, pairs[i].1), expert as u32);
        self.group_input.insert((layer, pairs[i].1), row);
        Ok(())
    }
}

pub(super) enum ProbeStage {
    Layer,
    Attention,
    MoeInput,
    Shared,
    GatedShared,
    MoeOutput,
    RouterProbs,
    RouterWeights,
    ExpertDown,
}

pub struct ProbeRows {
    pub logits: Vec<f32>,
    pub layers: Vec<Vec<f32>>,
    pub attention: Vec<Vec<f32>>,
    pub moe_input: Vec<Vec<f32>>,
    pub shared: Vec<Vec<f32>>,
    pub gated_shared: Vec<Vec<f32>>,
    pub moe_output: Vec<Vec<f32>>,
    pub router_probs: Vec<Vec<f32>>,
    pub router_weights: Vec<Vec<f32>>,
    pub expert_down: Vec<Vec<f32>>,
    pub group_input: std::collections::BTreeMap<(usize, u32), Vec<f32>>,
    pub selected: std::collections::BTreeMap<(usize, u32), u32>,
}

impl QwenEngine<'_> {
    pub(super) fn capture(&mut self, base: usize, tokens: &[u32], stage: ProbeStage) -> Result<()> {
        if let Some(probe) = &mut self.prefill_probe {
            let (stream, width) = match stage {
                ProbeStage::MoeInput => (&self.chunk.x_in, self.d.hidden),
                ProbeStage::Shared => (&self.chunk.tmp_h, self.d.hidden),
                ProbeStage::GatedShared => (&self.chunk.sub, self.d.hidden),
                ProbeStage::MoeOutput => (&self.chunk.moe_out, self.d.hidden),
                ProbeStage::RouterProbs => (&self.chunk.router, self.d.n_experts),
                ProbeStage::RouterWeights => (&self.chunk.weights, self.d.top_k),
                ProbeStage::ExpertDown => (&self.chunk.acc, self.d.top_k * self.d.hidden),
                _ => (&self.chunk.stream, self.d.hc_stream),
            };
            let chunk = ProbeChunk {
                stream,
                base,
                tokens,
                hc_stream: width,
            };
            probe.capture(chunk, stage)?;
        }
        Ok(())
    }

    /// Run prefill and return `(layer, token-position)` streams in the reference's
    /// `output_hidden_states` layout: embedding plus `n_layers` rows of `hc * hidden` f32.
    pub fn prefill_probe(&mut self, prompt: &[u32], position: usize) -> Result<ProbeRows> {
        let prompt = prompt
            .get(..=position)
            .context("prefill probe position is outside the prompt")?;
        self.prefill_probe = Some(PrefillProbe::new(position));
        self.prefill_chunked(prompt, PREFILL_CHUNK, false)?;
        let probe = self
            .prefill_probe
            .take()
            .context("prefill probe was not armed")?;
        Ok(ProbeRows {
            logits: self.logits()?,
            layers: probe.layers,
            attention: probe.attention,
            moe_input: probe.moe_input,
            shared: probe.shared,
            gated_shared: probe.gated_shared,
            moe_output: probe.moe_output,
            router_probs: probe.router_probs,
            router_weights: probe.router_weights,
            expert_down: probe.expert_down,
            group_input: probe.group_input,
            selected: probe.selected,
        })
    }
}
