---
title: "diffusion, from noise up"
date: 2026-12-02
description: "how diffusion models learn to un-destroy data: the forward process, why predicting noise is enough, and the tricks that make sampling fast."
tags: [diffusion, math, generative]
---

here's the whole idea in one sentence: **destroying data is easy, so learn to undo the destruction one small step at a time.**

that's it. no adversary, no clever latent bottleneck. you take a picture, add a little gaussian noise, add a little more, keep going until it's pure static. then you train a network to walk backwards. once it can, you hand it fresh static and it walks you to a picture that never existed.

i spend most of my time making these models fast enough to serve, so this post goes the whole way: the math, a training loop that fits on a screen, and where the compute actually goes.

## the forward process: ruining things on purpose

pick a schedule of small numbers $\beta_1, \dots, \beta_T$ (ddpm uses $T = 1000$, with $\beta$ rising linearly from $10^{-4}$ to $0.02$). each step shrinks the data a bit and adds noise:

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t \mathbf{I}\right)
$$

the $\sqrt{1-\beta_t}$ isn't decoration. if $x_{t-1}$ has unit variance, then $x_t$ has variance $(1-\beta_t) + \beta_t = 1$. the signal fades while the total energy stays put, so we land on a standard gaussian instead of something that blows up.

here's what that does to 140 points sitting on a ring of radius 2, using the exact ddpm schedule:

<figure>
<svg class="fig-forward" viewBox="0 0 656 142" role="img" aria-label="points on a ring dissolving into gaussian noise as t goes from 0 to 1000"><rect class="frame" x="0" y="0" width="120" height="120" rx="6"/><g class="pts"><circle cx="85.8" cy="33.3" r="1.6"/><circle cx="57.8" cy="22.5" r="1.6"/><circle cx="38.4" cy="91.0" r="1.6"/><circle cx="97.4" cy="54.2" r="1.6"/><circle cx="63.9" cy="97.4" r="1.6"/><circle cx="53.6" cy="94.7" r="1.6"/><circle cx="90.7" cy="81.7" r="1.6"/><circle cx="24.6" cy="70.0" r="1.6"/><circle cx="67.6" cy="23.2" r="1.6"/><circle cx="65.6" cy="22.7" r="1.6"/><circle cx="64.1" cy="22.1" r="1.6"/><circle cx="23.7" cy="50.4" r="1.6"/><circle cx="78.3" cy="92.4" r="1.6"/><circle cx="76.6" cy="25.6" r="1.6"/><circle cx="86.4" cy="32.9" r="1.6"/><circle cx="51.9" cy="96.8" r="1.6"/><circle cx="77.7" cy="93.6" r="1.6"/><circle cx="29.4" cy="80.8" r="1.6"/><circle cx="22.3" cy="61.4" r="1.6"/><circle cx="62.0" cy="23.5" r="1.6"/><circle cx="76.0" cy="27.2" r="1.6"/><circle cx="42.2" cy="92.6" r="1.6"/><circle cx="22.8" cy="63.1" r="1.6"/><circle cx="30.4" cy="36.7" r="1.6"/><circle cx="95.3" cy="52.4" r="1.6"/><circle cx="28.3" cy="80.4" r="1.6"/><circle cx="24.1" cy="60.7" r="1.6"/><circle cx="24.1" cy="69.8" r="1.6"/><circle cx="23.8" cy="63.6" r="1.6"/><circle cx="23.6" cy="49.3" r="1.6"/><circle cx="97.8" cy="69.9" r="1.6"/><circle cx="77.2" cy="94.9" r="1.6"/><circle cx="72.4" cy="95.1" r="1.6"/><circle cx="28.2" cy="42.6" r="1.6"/><circle cx="26.4" cy="74.9" r="1.6"/><circle cx="22.1" cy="55.8" r="1.6"/><circle cx="22.7" cy="69.9" r="1.6"/><circle cx="24.5" cy="50.1" r="1.6"/><circle cx="75.0" cy="27.3" r="1.6"/><circle cx="71.7" cy="97.4" r="1.6"/><circle cx="59.5" cy="23.7" r="1.6"/><circle cx="92.6" cy="41.3" r="1.6"/><circle cx="61.3" cy="97.0" r="1.6"/><circle cx="33.3" cy="86.2" r="1.6"/><circle cx="79.6" cy="28.5" r="1.6"/><circle cx="54.4" cy="23.9" r="1.6"/><circle cx="43.4" cy="26.2" r="1.6"/><circle cx="31.1" cy="35.2" r="1.6"/><circle cx="90.0" cy="37.0" r="1.6"/><circle cx="68.2" cy="24.8" r="1.6"/><circle cx="97.7" cy="55.0" r="1.6"/><circle cx="53.5" cy="95.5" r="1.6"/><circle cx="43.0" cy="93.9" r="1.6"/><circle cx="97.4" cy="66.8" r="1.6"/><circle cx="65.7" cy="23.8" r="1.6"/><circle cx="26.1" cy="76.0" r="1.6"/><circle cx="94.2" cy="44.1" r="1.6"/><circle cx="86.0" cy="84.7" r="1.6"/><circle cx="47.6" cy="25.7" r="1.6"/><circle cx="27.6" cy="41.0" r="1.6"/><circle cx="88.8" cy="85.5" r="1.6"/><circle cx="95.9" cy="69.1" r="1.6"/><circle cx="86.7" cy="87.9" r="1.6"/><circle cx="21.9" cy="61.5" r="1.6"/><circle cx="69.8" cy="24.8" r="1.6"/><circle cx="74.0" cy="23.9" r="1.6"/><circle cx="48.5" cy="24.1" r="1.6"/><circle cx="86.1" cy="87.2" r="1.6"/><circle cx="70.1" cy="21.8" r="1.6"/><circle cx="67.3" cy="96.2" r="1.6"/><circle cx="44.0" cy="95.2" r="1.6"/><circle cx="40.2" cy="29.8" r="1.6"/><circle cx="23.4" cy="56.4" r="1.6"/><circle cx="54.7" cy="96.8" r="1.6"/><circle cx="92.2" cy="78.4" r="1.6"/><circle cx="30.2" cy="82.8" r="1.6"/><circle cx="39.4" cy="26.6" r="1.6"/><circle cx="32.1" cy="83.3" r="1.6"/><circle cx="84.3" cy="32.0" r="1.6"/><circle cx="98.1" cy="50.0" r="1.6"/><circle cx="69.3" cy="97.2" r="1.6"/><circle cx="32.1" cy="85.7" r="1.6"/><circle cx="26.2" cy="75.8" r="1.6"/><circle cx="57.0" cy="23.5" r="1.6"/><circle cx="92.7" cy="76.8" r="1.6"/><circle cx="68.7" cy="96.6" r="1.6"/><circle cx="42.4" cy="92.7" r="1.6"/><circle cx="88.8" cy="84.6" r="1.6"/><circle cx="97.0" cy="62.6" r="1.6"/><circle cx="78.7" cy="25.9" r="1.6"/><circle cx="90.7" cy="37.9" r="1.6"/><circle cx="97.5" cy="67.4" r="1.6"/><circle cx="58.8" cy="22.4" r="1.6"/><circle cx="38.5" cy="90.6" r="1.6"/><circle cx="96.9" cy="62.9" r="1.6"/><circle cx="24.2" cy="48.1" r="1.6"/><circle cx="94.5" cy="79.9" r="1.6"/><circle cx="89.0" cy="34.6" r="1.6"/><circle cx="95.8" cy="65.1" r="1.6"/><circle cx="40.2" cy="90.7" r="1.6"/><circle cx="46.8" cy="24.5" r="1.6"/><circle cx="53.8" cy="23.3" r="1.6"/><circle cx="37.0" cy="92.4" r="1.6"/><circle cx="30.7" cy="35.4" r="1.6"/><circle cx="45.9" cy="27.4" r="1.6"/><circle cx="47.2" cy="23.5" r="1.6"/><circle cx="26.4" cy="78.3" r="1.6"/><circle cx="97.2" cy="54.8" r="1.6"/><circle cx="24.8" cy="71.7" r="1.6"/><circle cx="34.8" cy="86.6" r="1.6"/><circle cx="22.9" cy="58.8" r="1.6"/><circle cx="22.6" cy="60.7" r="1.6"/><circle cx="96.4" cy="70.3" r="1.6"/><circle cx="97.7" cy="64.3" r="1.6"/><circle cx="87.3" cy="36.9" r="1.6"/><circle cx="50.3" cy="24.2" r="1.6"/><circle cx="92.5" cy="79.8" r="1.6"/><circle cx="91.4" cy="83.4" r="1.6"/><circle cx="80.2" cy="93.0" r="1.6"/><circle cx="75.9" cy="26.0" r="1.6"/><circle cx="51.4" cy="97.2" r="1.6"/><circle cx="96.1" cy="45.6" r="1.6"/><circle cx="22.5" cy="71.9" r="1.6"/><circle cx="23.4" cy="48.6" r="1.6"/><circle cx="59.5" cy="22.3" r="1.6"/><circle cx="27.2" cy="41.4" r="1.6"/><circle cx="37.3" cy="30.0" r="1.6"/><circle cx="58.3" cy="23.4" r="1.6"/><circle cx="29.0" cy="38.6" r="1.6"/><circle cx="96.4" cy="58.4" r="1.6"/><circle cx="36.4" cy="89.6" r="1.6"/><circle cx="55.7" cy="96.2" r="1.6"/><circle cx="23.0" cy="54.1" r="1.6"/><circle cx="26.9" cy="75.1" r="1.6"/><circle cx="53.9" cy="23.2" r="1.6"/><circle cx="91.9" cy="43.8" r="1.6"/><circle cx="80.4" cy="30.3" r="1.6"/><circle cx="45.2" cy="27.0" r="1.6"/><circle cx="33.6" cy="34.4" r="1.6"/><circle cx="30.2" cy="82.6" r="1.6"/></g><text x="60.0" y="136" text-anchor="middle">t = 0</text><rect class="frame" x="134" y="0" width="120" height="120" rx="6"/><g class="pts"><circle cx="223.5" cy="34.7" r="1.6"/><circle cx="192.9" cy="20.8" r="1.6"/><circle cx="173.5" cy="86.4" r="1.6"/><circle cx="230.9" cy="55.4" r="1.6"/><circle cx="195.7" cy="101.5" r="1.6"/><circle cx="185.5" cy="90.9" r="1.6"/><circle cx="227.0" cy="76.9" r="1.6"/><circle cx="168.0" cy="67.5" r="1.6"/><circle cx="203.1" cy="28.0" r="1.6"/><circle cx="198.7" cy="16.1" r="1.6"/><circle cx="199.7" cy="23.1" r="1.6"/><circle cx="159.2" cy="56.7" r="1.6"/><circle cx="209.4" cy="96.2" r="1.6"/><circle cx="203.4" cy="23.6" r="1.6"/><circle cx="223.2" cy="33.9" r="1.6"/><circle cx="187.1" cy="99.5" r="1.6"/><circle cx="212.9" cy="90.6" r="1.6"/><circle cx="168.8" cy="75.4" r="1.6"/><circle cx="158.5" cy="61.8" r="1.6"/><circle cx="193.3" cy="26.0" r="1.6"/><circle cx="211.8" cy="25.9" r="1.6"/><circle cx="176.5" cy="86.7" r="1.6"/><circle cx="159.4" cy="63.0" r="1.6"/><circle cx="164.2" cy="36.8" r="1.6"/><circle cx="225.7" cy="55.7" r="1.6"/><circle cx="163.9" cy="82.0" r="1.6"/><circle cx="157.8" cy="56.7" r="1.6"/><circle cx="158.0" cy="65.3" r="1.6"/><circle cx="158.3" cy="58.6" r="1.6"/><circle cx="159.6" cy="55.2" r="1.6"/><circle cx="235.2" cy="70.4" r="1.6"/><circle cx="204.6" cy="94.0" r="1.6"/><circle cx="206.7" cy="98.7" r="1.6"/><circle cx="160.8" cy="41.0" r="1.6"/><circle cx="165.5" cy="71.0" r="1.6"/><circle cx="160.7" cy="52.2" r="1.6"/><circle cx="149.2" cy="72.1" r="1.6"/><circle cx="159.6" cy="59.0" r="1.6"/><circle cx="211.2" cy="24.9" r="1.6"/><circle cx="203.0" cy="98.1" r="1.6"/><circle cx="190.5" cy="24.3" r="1.6"/><circle cx="226.0" cy="41.6" r="1.6"/><circle cx="192.0" cy="95.2" r="1.6"/><circle cx="166.5" cy="82.7" r="1.6"/><circle cx="214.3" cy="33.8" r="1.6"/><circle cx="183.8" cy="24.2" r="1.6"/><circle cx="176.1" cy="25.2" r="1.6"/><circle cx="168.2" cy="35.5" r="1.6"/><circle cx="218.1" cy="41.2" r="1.6"/><circle cx="203.9" cy="28.7" r="1.6"/><circle cx="234.7" cy="55.4" r="1.6"/><circle cx="189.3" cy="97.9" r="1.6"/><circle cx="176.9" cy="103.0" r="1.6"/><circle cx="230.2" cy="64.8" r="1.6"/><circle cx="196.7" cy="27.1" r="1.6"/><circle cx="160.4" cy="75.6" r="1.6"/><circle cx="225.1" cy="42.2" r="1.6"/><circle cx="214.2" cy="80.7" r="1.6"/><circle cx="177.2" cy="28.9" r="1.6"/><circle cx="166.4" cy="44.5" r="1.6"/><circle cx="217.0" cy="84.8" r="1.6"/><circle cx="226.4" cy="72.6" r="1.6"/><circle cx="218.0" cy="89.9" r="1.6"/><circle cx="153.3" cy="64.8" r="1.6"/><circle cx="208.9" cy="27.5" r="1.6"/><circle cx="210.9" cy="29.1" r="1.6"/><circle cx="184.4" cy="28.7" r="1.6"/><circle cx="218.2" cy="84.7" r="1.6"/><circle cx="202.2" cy="28.8" r="1.6"/><circle cx="199.4" cy="96.1" r="1.6"/><circle cx="180.1" cy="97.9" r="1.6"/><circle cx="173.5" cy="30.0" r="1.6"/><circle cx="152.6" cy="56.8" r="1.6"/><circle cx="186.1" cy="94.8" r="1.6"/><circle cx="225.3" cy="78.6" r="1.6"/><circle cx="156.8" cy="82.8" r="1.6"/><circle cx="172.5" cy="30.1" r="1.6"/><circle cx="164.9" cy="87.1" r="1.6"/><circle cx="218.5" cy="30.2" r="1.6"/><circle cx="233.4" cy="51.9" r="1.6"/><circle cx="208.6" cy="93.8" r="1.6"/><circle cx="163.4" cy="85.8" r="1.6"/><circle cx="155.4" cy="75.9" r="1.6"/><circle cx="193.4" cy="19.9" r="1.6"/><circle cx="224.8" cy="82.4" r="1.6"/><circle cx="202.0" cy="91.6" r="1.6"/><circle cx="177.1" cy="88.0" r="1.6"/><circle cx="225.1" cy="79.2" r="1.6"/><circle cx="232.4" cy="64.7" r="1.6"/><circle cx="213.9" cy="18.2" r="1.6"/><circle cx="222.6" cy="44.3" r="1.6"/><circle cx="237.8" cy="65.9" r="1.6"/><circle cx="190.8" cy="25.0" r="1.6"/><circle cx="167.8" cy="87.8" r="1.6"/><circle cx="230.8" cy="64.9" r="1.6"/><circle cx="157.4" cy="49.6" r="1.6"/><circle cx="231.5" cy="80.2" r="1.6"/><circle cx="227.0" cy="37.7" r="1.6"/><circle cx="227.3" cy="66.6" r="1.6"/><circle cx="172.8" cy="90.6" r="1.6"/><circle cx="184.3" cy="21.1" r="1.6"/><circle cx="184.4" cy="19.7" r="1.6"/><circle cx="171.6" cy="86.7" r="1.6"/><circle cx="164.6" cy="38.5" r="1.6"/><circle cx="182.6" cy="25.8" r="1.6"/><circle cx="179.9" cy="24.0" r="1.6"/><circle cx="161.4" cy="77.0" r="1.6"/><circle cx="225.1" cy="58.8" r="1.6"/><circle cx="159.5" cy="70.7" r="1.6"/><circle cx="167.5" cy="91.9" r="1.6"/><circle cx="161.8" cy="59.8" r="1.6"/><circle cx="153.8" cy="55.5" r="1.6"/><circle cx="233.5" cy="66.8" r="1.6"/><circle cx="233.8" cy="62.4" r="1.6"/><circle cx="217.7" cy="37.1" r="1.6"/><circle cx="185.6" cy="22.7" r="1.6"/><circle cx="227.6" cy="82.8" r="1.6"/><circle cx="223.0" cy="84.1" r="1.6"/><circle cx="213.3" cy="95.3" r="1.6"/><circle cx="203.7" cy="30.5" r="1.6"/><circle cx="186.6" cy="96.7" r="1.6"/><circle cx="231.5" cy="52.0" r="1.6"/><circle cx="155.7" cy="68.8" r="1.6"/><circle cx="151.6" cy="52.3" r="1.6"/><circle cx="188.1" cy="19.0" r="1.6"/><circle cx="161.8" cy="43.5" r="1.6"/><circle cx="172.2" cy="30.7" r="1.6"/><circle cx="195.3" cy="20.1" r="1.6"/><circle cx="166.4" cy="37.8" r="1.6"/><circle cx="232.3" cy="55.8" r="1.6"/><circle cx="174.6" cy="95.2" r="1.6"/><circle cx="190.9" cy="95.3" r="1.6"/><circle cx="158.1" cy="55.0" r="1.6"/><circle cx="161.2" cy="73.2" r="1.6"/><circle cx="188.6" cy="23.3" r="1.6"/><circle cx="221.9" cy="48.2" r="1.6"/><circle cx="211.7" cy="36.6" r="1.6"/><circle cx="177.7" cy="30.3" r="1.6"/><circle cx="162.2" cy="41.1" r="1.6"/><circle cx="163.1" cy="84.1" r="1.6"/></g><text x="194.0" y="136" text-anchor="middle">t = 50</text><rect class="frame" x="268" y="0" width="120" height="120" rx="6"/><g class="pts"><circle cx="361.8" cy="39.1" r="1.6"/><circle cx="329.0" cy="20.9" r="1.6"/><circle cx="311.1" cy="76.4" r="1.6"/><circle cx="361.3" cy="57.7" r="1.6"/><circle cx="325.7" cy="105.7" r="1.6"/><circle cx="316.3" cy="82.2" r="1.6"/><circle cx="362.4" cy="67.2" r="1.6"/><circle cx="320.3" cy="62.7" r="1.6"/><circle cx="339.1" cy="38.8" r="1.6"/><circle cx="330.9" cy="7.9" r="1.6"/><circle cx="336.2" cy="27.6" r="1.6"/><circle cx="298.5" cy="67.9" r="1.6"/><circle cx="337.0" cy="100.1" r="1.6"/><circle cx="324.1" cy="22.8" r="1.6"/><circle cx="359.8" cy="37.5" r="1.6"/><circle cx="323.8" cy="101.3" r="1.6"/><circle cx="347.6" cy="83.1" r="1.6"/><circle cx="314.2" cy="64.9" r="1.6"/><circle cx="298.8" cy="62.3" r="1.6"/><circle cx="322.6" cy="32.9" r="1.6"/><circle cx="347.6" cy="26.1" r="1.6"/><circle cx="312.3" cy="74.5" r="1.6"/><circle cx="300.6" cy="62.6" r="1.6"/><circle cx="300.1" cy="38.7" r="1.6"/><circle cx="351.1" cy="61.8" r="1.6"/><circle cx="302.9" cy="83.1" r="1.6"/><circle cx="293.8" cy="50.0" r="1.6"/><circle cx="294.5" cy="57.3" r="1.6"/><circle cx="295.9" cy="50.0" r="1.6"/><circle cx="299.7" cy="65.8" r="1.6"/><circle cx="372.2" cy="70.6" r="1.6"/><circle cx="326.2" cy="89.9" r="1.6"/><circle cx="340.4" cy="102.3" r="1.6"/><circle cx="294.6" cy="39.8" r="1.6"/><circle cx="310.5" cy="63.3" r="1.6"/><circle cx="305.0" cy="46.5" r="1.6"/><circle cx="273.3" cy="75.1" r="1.6"/><circle cx="298.1" cy="74.6" r="1.6"/><circle cx="347.9" cy="23.3" r="1.6"/><circle cx="331.7" cy="96.5" r="1.6"/><circle cx="319.4" cy="28.0" r="1.6"/><circle cx="356.6" cy="43.4" r="1.6"/><circle cx="320.3" cy="89.5" r="1.6"/><circle cx="301.3" cy="75.0" r="1.6"/><circle cx="348.1" cy="44.9" r="1.6"/><circle cx="310.5" cy="27.4" r="1.6"/><circle cx="309.1" cy="26.0" r="1.6"/><circle cx="309.4" cy="37.8" r="1.6"/><circle cx="340.0" cy="50.0" r="1.6"/><circle cx="340.2" cy="37.9" r="1.6"/><circle cx="371.0" cy="56.4" r="1.6"/><circle cx="326.7" cy="99.2" r="1.6"/><circle cx="312.1" cy="115.8" r="1.6"/><circle cx="359.3" cy="61.1" r="1.6"/><circle cx="325.3" cy="35.2" r="1.6"/><circle cx="297.5" cy="73.6" r="1.6"/><circle cx="351.3" cy="40.1" r="1.6"/><circle cx="336.7" cy="72.2" r="1.6"/><circle cx="304.8" cy="36.8" r="1.6"/><circle cx="310.8" cy="51.8" r="1.6"/><circle cx="339.2" cy="81.9" r="1.6"/><circle cx="351.9" cy="77.7" r="1.6"/><circle cx="345.6" cy="91.2" r="1.6"/><circle cx="285.8" cy="70.2" r="1.6"/><circle cx="350.7" cy="34.7" r="1.6"/><circle cx="348.8" cy="40.2" r="1.6"/><circle cx="322.5" cy="39.0" r="1.6"/><circle cx="347.2" cy="78.6" r="1.6"/><circle cx="332.3" cy="43.2" r="1.6"/><circle cx="329.7" cy="93.4" r="1.6"/><circle cx="318.8" cy="99.9" r="1.6"/><circle cx="307.9" cy="32.7" r="1.6"/><circle cx="281.2" cy="57.7" r="1.6"/><circle cx="316.1" cy="88.8" r="1.6"/><circle cx="355.5" cy="77.7" r="1.6"/><circle cx="280.6" cy="81.2" r="1.6"/><circle cx="306.5" cy="38.5" r="1.6"/><circle cx="298.8" cy="91.7" r="1.6"/><circle cx="351.1" cy="29.4" r="1.6"/><circle cx="366.9" cy="55.7" r="1.6"/><circle cx="350.8" cy="85.6" r="1.6"/><circle cx="295.0" cy="84.0" r="1.6"/><circle cx="283.9" cy="75.0" r="1.6"/><circle cx="331.5" cy="16.6" r="1.6"/><circle cx="353.4" cy="90.4" r="1.6"/><circle cx="334.2" cy="80.7" r="1.6"/><circle cx="313.7" cy="77.9" r="1.6"/><circle cx="360.7" cy="68.3" r="1.6"/><circle cx="366.0" cy="68.0" r="1.6"/><circle cx="348.4" cy="7.8" r="1.6"/><circle cx="350.7" cy="56.5" r="1.6"/><circle cx="379.5" cy="63.0" r="1.6"/><circle cx="321.5" cy="32.0" r="1.6"/><circle cx="295.6" cy="81.0" r="1.6"/><circle cx="362.0" cy="68.0" r="1.6"/><circle cx="292.6" cy="53.1" r="1.6"/><circle cx="367.9" cy="79.2" r="1.6"/><circle cx="365.7" cy="44.7" r="1.6"/><circle cx="354.4" cy="68.7" r="1.6"/><circle cx="305.8" cy="88.0" r="1.6"/><circle cx="325.2" cy="18.0" r="1.6"/><circle cx="313.2" cy="16.4" r="1.6"/><circle cx="308.4" cy="74.9" r="1.6"/><circle cx="300.6" cy="45.5" r="1.6"/><circle cx="322.3" cy="25.7" r="1.6"/><circle cx="312.7" cy="27.5" r="1.6"/><circle cx="299.4" cy="73.5" r="1.6"/><circle cx="346.1" cy="65.9" r="1.6"/><circle cx="297.2" cy="68.1" r="1.6"/><circle cx="301.2" cy="98.8" r="1.6"/><circle cx="306.8" cy="61.6" r="1.6"/><circle cx="285.8" cy="46.8" r="1.6"/><circle cx="370.1" cy="60.1" r="1.6"/><circle cx="368.7" cy="58.9" r="1.6"/><circle cx="343.7" cy="39.2" r="1.6"/><circle cx="322.5" cy="22.8" r="1.6"/><circle cx="361.0" cy="86.3" r="1.6"/><circle cx="350.6" cy="83.6" r="1.6"/><circle cx="344.2" cy="96.8" r="1.6"/><circle cx="326.2" cy="40.4" r="1.6"/><circle cx="323.1" cy="93.1" r="1.6"/><circle cx="365.1" cy="63.6" r="1.6"/><circle cx="291.2" cy="62.8" r="1.6"/><circle cx="278.6" cy="59.3" r="1.6"/><circle cx="313.1" cy="16.1" r="1.6"/><circle cx="299.2" cy="48.5" r="1.6"/><circle cx="309.2" cy="34.2" r="1.6"/><circle cx="334.3" cy="17.4" r="1.6"/><circle cx="308.4" cy="38.1" r="1.6"/><circle cx="366.9" cy="51.6" r="1.6"/><circle cx="317.2" cy="102.2" r="1.6"/><circle cx="327.2" cy="91.4" r="1.6"/><circle cx="296.6" cy="56.9" r="1.6"/><circle cx="298.0" cy="69.1" r="1.6"/><circle cx="324.3" cy="26.3" r="1.6"/><circle cx="346.9" cy="56.6" r="1.6"/><circle cx="339.6" cy="49.2" r="1.6"/><circle cx="310.4" cy="38.1" r="1.6"/><circle cx="289.0" cy="54.1" r="1.6"/><circle cx="297.5" cy="85.0" r="1.6"/></g><text x="328.0" y="136" text-anchor="middle">t = 150</text><rect class="frame" x="402" y="0" width="120" height="120" rx="6"/><g class="pts"><circle cx="496.6" cy="47.9" r="1.6"/><circle cx="465.6" cy="26.5" r="1.6"/><circle cx="452.2" cy="60.9" r="1.6"/><circle cx="485.7" cy="61.1" r="1.6"/><circle cx="454.8" cy="104.5" r="1.6"/><circle cx="447.9" cy="67.4" r="1.6"/><circle cx="493.3" cy="53.3" r="1.6"/><circle cx="479.6" cy="55.9" r="1.6"/><circle cx="474.1" cy="56.1" r="1.6"/><circle cx="462.0" cy="4.5" r="1.6"/><circle cx="472.3" cy="38.2" r="1.6"/><circle cx="443.7" cy="81.6" r="1.6"/><circle cx="461.3" cy="99.5" r="1.6"/><circle cx="441.2" cy="27.2" r="1.6"/><circle cx="492.7" cy="45.6" r="1.6"/><circle cx="461.9" cy="97.8" r="1.6"/><circle cx="479.7" cy="69.9" r="1.6"/><circle cx="465.2" cy="50.3" r="1.6"/><circle cx="445.5" cy="62.7" r="1.6"/><circle cx="451.2" cy="45.9" r="1.6"/><circle cx="481.1" cy="31.2" r="1.6"/><circle cx="451.1" cy="56.2" r="1.6"/><circle cx="448.1" cy="61.7" r="1.6"/><circle cx="440.6" cy="44.2" r="1.6"/><circle cx="470.3" cy="69.6" r="1.6"/><circle cx="447.2" cy="81.3" r="1.6"/><circle cx="435.5" cy="42.6" r="1.6"/><circle cx="436.6" cy="47.0" r="1.6"/><circle cx="439.2" cy="40.1" r="1.6"/><circle cx="445.9" cy="79.0" r="1.6"/><circle cx="503.8" cy="69.3" r="1.6"/><circle cx="444.1" cy="80.2" r="1.6"/><circle cx="472.1" cy="100.9" r="1.6"/><circle cx="433.2" cy="41.1" r="1.6"/><circle cx="461.5" cy="52.7" r="1.6"/><circle cx="456.1" cy="41.0" r="1.6"/><circle cx="402.3" cy="76.8" r="1.6"/><circle cx="442.4" cy="93.0" r="1.6"/><circle cx="482.6" cy="26.5" r="1.6"/><circle cx="458.1" cy="89.0" r="1.6"/><circle cx="448.0" cy="37.5" r="1.6"/><circle cx="481.9" cy="48.3" r="1.6"/><circle cx="447.9" cy="77.6" r="1.6"/><circle cx="440.2" cy="62.6" r="1.6"/><circle cx="478.9" cy="61.9" r="1.6"/><circle cx="437.4" cy="36.3" r="1.6"/><circle cx="444.5" cy="32.0" r="1.6"/><circle cx="455.6" cy="44.1" r="1.6"/><circle cx="456.2" cy="63.0" r="1.6"/><circle cx="475.5" cy="53.2" r="1.6"/><circle cx="501.9" cy="58.2" r="1.6"/><circle cx="465.5" cy="95.2" r="1.6"/><circle cx="482.4" cy="55.9" r="1.6"/><circle cx="452.5" cy="49.6" r="1.6"/><circle cx="439.9" cy="69.1" r="1.6"/><circle cx="471.7" cy="40.2" r="1.6"/><circle cx="454.3" cy="59.2" r="1.6"/><circle cx="433.7" cy="50.5" r="1.6"/><circle cx="461.1" cy="62.6" r="1.6"/><circle cx="456.0" cy="74.9" r="1.6"/><circle cx="471.1" cy="82.0" r="1.6"/><circle cx="468.5" cy="88.4" r="1.6"/><circle cx="423.9" cy="75.9" r="1.6"/><circle cx="491.7" cy="47.7" r="1.6"/><circle cx="485.0" cy="57.9" r="1.6"/><circle cx="462.7" cy="55.7" r="1.6"/><circle cx="471.7" cy="67.8" r="1.6"/><circle cx="460.6" cy="64.7" r="1.6"/><circle cx="458.5" cy="85.0" r="1.6"/><circle cx="460.3" cy="96.7" r="1.6"/><circle cx="445.2" cy="40.1" r="1.6"/><circle cx="414.9" cy="59.3" r="1.6"/><circle cx="446.6" cy="76.7" r="1.6"/><circle cx="480.6" cy="74.0" r="1.6"/><circle cx="408.0" cy="75.9" r="1.6"/><circle cx="443.6" cy="52.8" r="1.6"/><circle cx="437.0" cy="93.1" r="1.6"/><circle cx="479.8" cy="32.8" r="1.6"/><circle cx="494.6" cy="61.3" r="1.6"/><circle cx="492.4" cy="70.9" r="1.6"/><circle cx="430.6" cy="78.2" r="1.6"/><circle cx="417.0" cy="71.6" r="1.6"/><circle cx="470.5" cy="18.6" r="1.6"/><circle cx="476.4" cy="96.7" r="1.6"/><circle cx="465.0" cy="63.1" r="1.6"/><circle cx="453.1" cy="61.9" r="1.6"/><circle cx="492.2" cy="52.7" r="1.6"/><circle cx="494.0" cy="71.3" r="1.6"/><circle cx="480.2" cy="1.6" r="1.6"/><circle cx="473.7" cy="73.2" r="1.6"/><circle cx="516.2" cy="58.7" r="1.6"/><circle cx="452.1" cy="45.3" r="1.6"/><circle cx="426.0" cy="68.9" r="1.6"/><circle cx="487.3" cy="71.0" r="1.6"/><circle cx="433.4" cy="58.8" r="1.6"/><circle cx="499.2" cy="75.1" r="1.6"/><circle cx="500.3" cy="56.3" r="1.6"/><circle cx="475.6" cy="70.2" r="1.6"/><circle cx="441.7" cy="80.6" r="1.6"/><circle cx="468.7" cy="20.1" r="1.6"/><circle cx="442.5" cy="18.3" r="1.6"/><circle cx="448.9" cy="57.1" r="1.6"/><circle cx="441.2" cy="56.8" r="1.6"/><circle cx="464.7" cy="30.4" r="1.6"/><circle cx="447.3" cy="36.8" r="1.6"/><circle cx="442.8" cy="66.9" r="1.6"/><circle cx="460.3" cy="74.4" r="1.6"/><circle cx="440.7" cy="63.5" r="1.6"/><circle cx="438.6" cy="102.4" r="1.6"/><circle cx="458.3" cy="63.8" r="1.6"/><circle cx="423.3" cy="37.2" r="1.6"/><circle cx="501.4" cy="51.3" r="1.6"/><circle cx="497.8" cy="54.4" r="1.6"/><circle cx="464.9" cy="45.0" r="1.6"/><circle cx="461.1" cy="28.3" r="1.6"/><circle cx="489.4" cy="87.2" r="1.6"/><circle cx="472.9" cy="79.5" r="1.6"/><circle cx="471.8" cy="93.5" r="1.6"/><circle cx="445.3" cy="56.4" r="1.6"/><circle cx="461.1" cy="83.5" r="1.6"/><circle cx="493.1" cy="78.5" r="1.6"/><circle cx="432.4" cy="54.5" r="1.6"/><circle cx="410.4" cy="68.7" r="1.6"/><circle cx="437.4" cy="18.7" r="1.6"/><circle cx="441.9" cy="56.7" r="1.6"/><circle cx="450.0" cy="42.5" r="1.6"/><circle cx="474.1" cy="20.0" r="1.6"/><circle cx="455.9" cy="41.6" r="1.6"/><circle cx="496.0" cy="47.2" r="1.6"/><circle cx="464.2" cy="105.4" r="1.6"/><circle cx="464.4" cy="81.5" r="1.6"/><circle cx="441.1" cy="59.9" r="1.6"/><circle cx="440.2" cy="62.2" r="1.6"/><circle cx="461.1" cy="35.0" r="1.6"/><circle cx="466.3" cy="68.2" r="1.6"/><circle cx="463.9" cy="67.4" r="1.6"/><circle cx="445.1" cy="51.7" r="1.6"/><circle cx="419.2" cy="72.2" r="1.6"/><circle cx="436.4" cy="82.6" r="1.6"/></g><text x="462.0" y="136" text-anchor="middle">t = 300</text><rect class="frame" x="536" y="0" width="120" height="120" rx="6"/><g class="pts"><circle cx="619.8" cy="65.9" r="1.6"/><circle cx="602.3" cy="47.0" r="1.6"/><circle cx="600.8" cy="36.4" r="1.6"/><circle cx="596.5" cy="66.1" r="1.6"/><circle cx="583.6" cy="87.3" r="1.6"/><circle cx="582.9" cy="41.8" r="1.6"/><circle cx="611.7" cy="34.0" r="1.6"/><circle cx="646.9" cy="46.7" r="1.6"/><circle cx="605.4" cy="84.4" r="1.6"/><circle cx="591.5" cy="18.6" r="1.6"/><circle cx="606.0" cy="62.3" r="1.6"/><circle cx="601.6" cy="95.5" r="1.6"/><circle cx="580.5" cy="84.8" r="1.6"/><circle cx="556.0" cy="45.4" r="1.6"/><circle cx="614.3" cy="63.1" r="1.6"/><circle cx="602.4" cy="79.1" r="1.6"/><circle cx="604.6" cy="45.9" r="1.6"/><circle cx="624.6" cy="30.9" r="1.6"/><circle cx="604.9" cy="62.4" r="1.6"/><circle cx="580.5" cy="71.1" r="1.6"/><circle cx="607.7" cy="49.2" r="1.6"/><circle cx="596.2" cy="29.0" r="1.6"/><circle cx="607.9" cy="59.7" r="1.6"/><circle cx="592.2" cy="58.4" r="1.6"/><circle cx="578.4" cy="78.3" r="1.6"/><circle cx="602.3" cy="71.1" r="1.6"/><circle cx="590.7" cy="37.1" r="1.6"/><circle cx="592.2" cy="35.4" r="1.6"/><circle cx="595.6" cy="31.6" r="1.6"/><circle cx="604.5" cy="92.9" r="1.6"/><circle cx="619.5" cy="63.9" r="1.6"/><circle cx="559.3" cy="58.1" r="1.6"/><circle cx="599.0" cy="84.4" r="1.6"/><circle cx="584.4" cy="49.6" r="1.6"/><circle cx="622.3" cy="38.7" r="1.6"/><circle cx="618.7" cy="39.0" r="1.6"/><circle cx="549.2" cy="73.7" r="1.6"/><circle cx="599.3" cy="110.3" r="1.6"/><circle cx="610.5" cy="43.1" r="1.6"/><circle cx="581.5" cy="67.4" r="1.6"/><circle cx="578.4" cy="60.1" r="1.6"/><circle cx="595.4" cy="60.0" r="1.6"/><circle cx="576.9" cy="53.0" r="1.6"/><circle cx="589.4" cy="42.3" r="1.6"/><circle cx="602.0" cy="87.6" r="1.6"/><circle cx="568.9" cy="58.5" r="1.6"/><circle cx="586.8" cy="51.0" r="1.6"/><circle cx="610.9" cy="59.5" r="1.6"/><circle cx="564.6" cy="82.3" r="1.6"/><circle cx="606.8" cy="79.5" r="1.6"/><circle cx="617.0" cy="61.7" r="1.6"/><circle cx="605.7" cy="76.8" r="1.6"/><circle cx="594.0" cy="115.7" r="1.6"/><circle cx="592.3" cy="49.3" r="1.6"/><circle cx="579.2" cy="75.6" r="1.6"/><circle cx="594.8" cy="58.9" r="1.6"/><circle cx="581.1" cy="47.2" r="1.6"/><circle cx="565.3" cy="39.3" r="1.6"/><circle cx="569.6" cy="75.2" r="1.6"/><circle cx="620.8" cy="78.5" r="1.6"/><circle cx="565.2" cy="58.7" r="1.6"/><circle cx="579.0" cy="81.0" r="1.6"/><circle cx="583.0" cy="74.1" r="1.6"/><circle cx="577.5" cy="79.3" r="1.6"/><circle cx="626.3" cy="72.4" r="1.6"/><circle cx="614.3" cy="86.1" r="1.6"/><circle cx="606.1" cy="83.2" r="1.6"/><circle cx="587.6" cy="48.3" r="1.6"/><circle cx="586.1" cy="96.6" r="1.6"/><circle cx="585.7" cy="63.2" r="1.6"/><circle cx="606.6" cy="78.9" r="1.6"/><circle cx="590.3" cy="58.6" r="1.6"/><circle cx="564.8" cy="62.0" r="1.6"/><circle cx="580.4" cy="52.0" r="1.6"/><circle cx="594.1" cy="63.2" r="1.6"/><circle cx="550.5" cy="62.2" r="1.6"/><circle cx="588.9" cy="77.5" r="1.6"/><circle cx="586.3" cy="83.8" r="1.6"/><circle cx="599.4" cy="47.5" r="1.6"/><circle cx="607.4" cy="69.7" r="1.6"/><circle cx="627.6" cy="44.2" r="1.6"/><circle cx="578.0" cy="62.8" r="1.6"/><circle cx="565.2" cy="62.3" r="1.6"/><circle cx="609.3" cy="36.0" r="1.6"/><circle cx="588.4" cy="93.6" r="1.6"/><circle cx="592.9" cy="34.7" r="1.6"/><circle cx="598.6" cy="36.3" r="1.6"/><circle cx="611.7" cy="30.9" r="1.6"/><circle cx="607.5" cy="72.5" r="1.6"/><circle cx="604.5" cy="12.2" r="1.6"/><circle cx="586.5" cy="94.7" r="1.6"/><circle cx="635.7" cy="52.4" r="1.6"/><circle cx="584.2" cy="71.1" r="1.6"/><circle cx="567.0" cy="47.0" r="1.6"/><circle cx="598.9" cy="71.9" r="1.6"/><circle cx="587.8" cy="67.9" r="1.6"/><circle cx="616.2" cy="63.5" r="1.6"/><circle cx="622.1" cy="75.5" r="1.6"/><circle cx="584.8" cy="69.1" r="1.6"/><circle cx="585.8" cy="61.9" r="1.6"/><circle cx="615.1" cy="37.1" r="1.6"/><circle cx="575.9" cy="35.8" r="1.6"/><circle cx="597.6" cy="30.4" r="1.6"/><circle cx="592.7" cy="75.5" r="1.6"/><circle cx="610.7" cy="48.1" r="1.6"/><circle cx="587.3" cy="59.4" r="1.6"/><circle cx="598.2" cy="54.3" r="1.6"/><circle cx="564.1" cy="82.6" r="1.6"/><circle cx="596.8" cy="55.2" r="1.6"/><circle cx="586.0" cy="93.2" r="1.6"/><circle cx="621.0" cy="65.8" r="1.6"/><circle cx="576.1" cy="30.1" r="1.6"/><circle cx="617.5" cy="40.6" r="1.6"/><circle cx="611.9" cy="49.4" r="1.6"/><circle cx="577.9" cy="59.3" r="1.6"/><circle cx="602.6" cy="47.9" r="1.6"/><circle cx="605.1" cy="79.0" r="1.6"/><circle cx="584.9" cy="66.4" r="1.6"/><circle cx="592.5" cy="76.6" r="1.6"/><circle cx="561.9" cy="82.6" r="1.6"/><circle cx="601.7" cy="60.4" r="1.6"/><circle cx="607.1" cy="95.3" r="1.6"/><circle cx="588.0" cy="43.4" r="1.6"/><circle cx="559.0" cy="80.2" r="1.6"/><circle cx="564.8" cy="37.1" r="1.6"/><circle cx="596.4" cy="70.6" r="1.6"/><circle cx="598.7" cy="61.5" r="1.6"/><circle cx="613.0" cy="37.8" r="1.6"/><circle cx="613.0" cy="53.4" r="1.6"/><circle cx="610.5" cy="44.8" r="1.6"/><circle cx="617.7" cy="94.6" r="1.6"/><circle cx="602.5" cy="58.8" r="1.6"/><circle cx="598.8" cy="64.6" r="1.6"/><circle cx="594.4" cy="50.8" r="1.6"/><circle cx="599.7" cy="57.4" r="1.6"/><circle cx="576.1" cy="83.5" r="1.6"/><circle cx="582.1" cy="93.2" r="1.6"/><circle cx="586.2" cy="75.7" r="1.6"/><circle cx="562.1" cy="96.2" r="1.6"/><circle cx="587.0" cy="71.0" r="1.6"/></g><text x="596.0" y="136" text-anchor="middle">t = 1000</text></svg>
<figcaption>the forward process on a toy dataset. by t = 300 the ring is barely there; by t = 1000 it's indistinguishable from noise.</figcaption>
</figure>

## the shortcut: jump to any $t$ in one shot

you never actually run that chain step by step. write $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$. since each step is "scale, then add independent gaussian noise", the noises stack into a single gaussian:

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar\alpha_t}\, x_0,\; (1 - \bar\alpha_t)\mathbf{I}\right)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon, \;\; \epsilon \sim \mathcal{N}(0, \mathbf{I})
$$

this one line is why diffusion training is cheap. to make a training example you sample a random $t$, sample $\epsilon$, and mix. no simulation.

$\bar\alpha_t$ is the dial. the ratio $\mathrm{SNR}(t) = \bar\alpha_t / (1 - \bar\alpha_t)$ tells you how much signal survives:

| $t$ | $\bar\alpha_t$ | snr | what it looks like |
|---|---|---|---|
| 50 | 0.971 | 33.5 | basically the data |
| 150 | 0.788 | 3.72 | blurry, but obvious |
| 300 | 0.396 | 0.66 | more noise than signal |
| 500 | 0.079 | 0.085 | a ghost |
| 1000 | 0.00004 | ≈ 0 | static |

notice how fast the linear schedule burns through the signal: half the steps are spent in the "a ghost or less" regime. that's the observation behind the cosine schedule,[^cosine] which sets $\bar\alpha_t$ directly so snr falls more evenly and fewer steps are wasted on pure noise.

## the reverse process: what we actually want

generation means sampling from $q(x_{t-1} \mid x_t)$. that's intractable, because it depends on the whole data distribution: given a noisy image, which clean image did it come from?

but if you *also* know $x_0$, it's just algebra with gaussians:

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\!\left(\tilde\mu_t,\; \tilde\beta_t \mathbf{I}\right),
\qquad
\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t,
\qquad
\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t
$$

so the reverse step is a gaussian whose mean needs one thing we don't have at sampling time: $x_0$. the model's job is to fill that gap.

## the trick: predict the noise

substitute $x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon\big) / \sqrt{\bar\alpha_t}$ into $\tilde\mu_t$ and it collapses to

$$
\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon \right)
$$

everything in there is known except $\epsilon$, the noise that was mixed in. so instead of asking a network for an image, ho et al.[^ddpm] ask it for the noise: $\epsilon_\theta(x_t, t) \approx \epsilon$. the variational bound on the likelihood turns into a weighted sum of squared errors on $\epsilon$, and dropping the weights works better in practice:

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\, x_0,\, \epsilon} \Big[ \big\| \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\; t\big) \big\|^2 \Big]
$$

a generative model whose loss is mean squared error. that's a big part of why diffusion trains so stably compared to gans.

### why this is secretly a score model

differentiate the log of $q(x_t \mid x_0)$:

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\, x_0}{1 - \bar\alpha_t} = -\frac{\epsilon}{\sqrt{1 - \bar\alpha_t}}
$$

so predicting noise is predicting the score, the direction that makes a sample more likely, up to a scale: $\epsilon_\theta \approx -\sqrt{1-\bar\alpha_t}\, \nabla_{x_t} \log p(x_t)$. sampling is gradient ascent on log-density with carefully added noise. this is the bridge to the score-based / sde view of diffusion, and it's why "denoiser", "score model" and "noise predictor" all name the same network.

## the code

the whole thing on a 2d toy. the network sees a noisy point and a sinusoidal embedding of $t$, and outputs a guess for the noise:

```python
import math, torch, torch.nn as nn

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas
abar = torch.cumprod(alphas, dim=0)

def q_sample(x0, t, eps):
    a = abar[t].view(-1, *[1] * (x0.dim() - 1))
    return a.sqrt() * x0 + (1 - a).sqrt() * eps

class EpsNet(nn.Module):
    def __init__(self, dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t):
        freqs = torch.exp(torch.arange(8) * -math.log(1000) / 8)
        ang = t[:, None].float() * freqs[None]
        return self.net(torch.cat([x, ang.sin(), ang.cos()], dim=-1))

def train_step(model, opt, x0):
    t = torch.randint(0, T, (x0.shape[0],))
    eps = torch.randn_like(x0)
    loss = (model(q_sample(x0, t, eps), t) - eps).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()
```

and the sampler, which is just the reverse-step mean from above plus fresh noise ($\sigma_t^2 = \beta_t$):

```python
@torch.no_grad()
def ddpm_sample(model, shape):
    x = torch.randn(shape)
    for t in reversed(range(T)):
        eps = model(x, torch.full((shape[0],), t))
        x = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    return x
```

i trained this on the ring from the figure for 6,000 steps (batch 512, adam, lr $10^{-3}$, on cpu). pure gaussian noise sits at an average radius of about 1.26. after 1,000 reverse steps, 2,000 samples land at radius **2.01 ± 0.06**, right on the ring.

## the catch: 1,000 forward passes per sample

that loop calls the network a thousand times. for a 2d toy, fine. for a video model, that's the bill. this is the part i think about most at work, and nearly every speedup is one of a few moves.

**take bigger steps (ddim).** song et al.[^ddim] noticed the training objective only pins down the marginals $q(x_t \mid x_0)$, not the step-by-step chain, so you can sample with a different, deterministic chain using the *same trained model*. predict the clean point, then jump straight to an earlier $t$:

$$
\hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}},
\qquad
x_{t'} = \sqrt{\bar\alpha_{t'}}\, \hat x_0 + \sqrt{1 - \bar\alpha_{t'}}\, \epsilon_\theta(x_t, t)
$$

```python
@torch.no_grad()
def ddim_sample(model, shape, steps=50):
    ts = torch.linspace(T - 1, 0, steps).long()
    x = torch.randn(shape)
    for i, t in enumerate(ts):
        eps = model(x, torch.full((shape[0],), int(t)))
        x0 = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()
        a_next = abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0)
        x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
    return x
```

on the same toy model, 50 ddim steps give radius **2.01 ± 0.10**: a 20× cut in network calls for a slightly fuzzier ring and no retraining. higher-order ode solvers push this further, and distillation can get you down to a handful of steps.

**make each step cheaper (latents).** run diffusion in an autoencoder's latent space instead of on pixels.[^ldm] with 8× downsampling, a $512 \times 512 \times 3$ image (786,432 numbers) becomes a $64 \times 64 \times 4$ latent (16,384 numbers), 48× fewer values per denoising step. video models lean on this even harder, because a time axis multiplies everything.

**know what guidance costs.** classifier-free guidance[^cfg] steers toward the prompt by extrapolating between a conditional and an unconditional prediction:

$$
\hat\epsilon = \epsilon_\theta(x_t, \varnothing) + w \big( \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing) \big)
$$

it works great, and it means two network evaluations per step. that's a 2× tax hiding inside every "number of steps" you see quoted, and a reason to batch the two passes together.

## what to take away

- the forward process is fixed and closed-form, so training is "pick $t$, mix in noise, regress the noise". that's why it scales.
- predicting $\epsilon$, predicting $x_0$, and predicting the score are the same thing in different units.
- sampling cost is (steps) × (cost per step) × (guidance passes). every production trick attacks one of those three factors.

next up, i want to write about flow matching, which straightens these noisy paths so you need even fewer steps. if you spot a mistake in the math, tell me. that's half the reason i write these.

[^ddpm]: ho, jain & abbeel, "denoising diffusion probabilistic models", 2020.
[^cosine]: nichol & dhariwal, "improved denoising diffusion probabilistic models", 2021.
[^ddim]: song, meng & ermon, "denoising diffusion implicit models", 2021.
[^ldm]: rombach et al., "high-resolution image synthesis with latent diffusion models", 2022.
[^cfg]: ho & salimans, "classifier-free diffusion guidance", 2022.
