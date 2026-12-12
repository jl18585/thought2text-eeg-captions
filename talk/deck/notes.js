// Speaker notes keyed by slide (plain text, spoken English). Lines starting with "[" are not spoken.
module.exports = {
  title: `[About 35 seconds]

Hi everyone. We're Qiheng and Juquan, and our project mentor is Chenqian Le.

Look at the two mugs on the right. They are a drawing, not data from our experiment. Imagine a participant looked at one of them while we recorded EEG, and a model turned that EEG into this sentence: "A mug sits on a table."

The sentence is correct. But which mug did the participant see? It fits both.

That question is our whole talk. Keep the mugs in mind; we come back to them at the end.`,

  stage1: `[About 55 seconds]

Thought2Text has three training stages. I'll take them one at a time.

Stage 1 trains the EEG encoder. On the left is the input: one trial, 128 channels by 440 time samples. The grey box is ChannelNet. It filters along time, then across electrodes, then shrinks the feature maps with residual blocks, and ends in one linear layer.

The encoder has two outputs, and these colors stay fixed for the whole talk. Blue is a 512-dimensional vector, z. Orange is a prediction over 40 classes, which becomes a word.

Each output has its own loss. z is pulled toward the CLIP feature of a sketch of the image, in green, with mean squared error. The class scores get a cross-entropy loss.

In our run the encoder reaches 57.8 percent accuracy on the test set, where chance is 2.5. The average cosine between z and its sketch feature is 0.52. So z points in a similar direction, but it is not a copy of the image feature.

[Only if asked] Learning rate 2e-5, batch size 16, best validation accuracy at epoch 90. The EEG is the 55 to 95 hertz band of a 1 kilohertz recording; we keep samples 20 to 459.`,

  stage2: `[About 50 seconds]

Stage 2 uses no EEG at all. Its job is to teach the language model how to read one extra token.

Follow the top row. A sketch goes through frozen CLIP and becomes the green feature v. The projector P is a single linear layer that maps 512 numbers to 4,096, the size of one token embedding in Mistral.

The second row is what the language model actually receives: the system prompt, then the token from P, then the object name in orange, then the instruction "Describe this image in one sentence."

The loss, in magenta, is next-word prediction on the reference caption. The dashed arrow is the important part. The gradient goes back through the frozen language model and changes only P. That is 2.1 million parameters. The 7-billion-parameter model is untouched.

After five epochs the validation loss falls from 5.44 to 2.72.

[Only if asked] For Qwen the projector maps 512 to 3,584. The loss under the author protocol also covers the prompt tokens.`,

  stage3: `[About 55 seconds]

Stage 3 is the same picture with one swap: the green sketch feature is replaced by the blue EEG vector z, which comes from the frozen Stage 1 encoder.

The projector does not start from zero. It starts as a copy of P from Stage 2 and is adapted for five epochs on EEG and caption pairs. The grey dashed box is a control we come back to in a minute: the same training, but the projector starts from random weights, so Stage 2 is skipped.

Now the strip at the bottom, which matters most for the rest of the talk. At test time there is no image and no true label. The encoder gives a predicted label, which is written into the prompt as text, and the vector z, which becomes one token. Those are the two routes into a caption.

In our reproduction, the label in the prompt was correct for 1,150 of the 1,987 test trials.

Next, one real trial going through all of this.`,

  trace1: `[About 55 seconds]

Here is one real test trial: participant 1 looking at an elephant photo.

Top row, left to right: the photo, the sketch that Stage 1 was trained to match, and the EEG trial itself, 128 channels by 440 samples.

On the right is the orange output. Stage 1 predicts "elephant" with 84 percent probability, which is the true class, so "elephant" is the word that goes into the prompt.

The bottom row is the blue output. On the left, the two strips are the sketch feature v and the EEG vector z, with the 512 dimensions sorted by v. z follows the same trend, with a lot of noise. The scatter in the middle shows the same thing dimension by dimension. The cosine for this trial is 0.62. On the right, we compare z with the sketch of every test picture: its own sketch ranks 5th out of 333.

Across all test trials the mean cosine is 0.52. So z is trained toward v, but it does not reproduce it.

[Only if asked] One dimension is far off the scale of the scatter plot, with v at minus 8.4 and z at minus 7.4. Without that one dimension the cosine for this trial is 0.43.

So for this trial the label is right. What happens to the sentence?`,

  trace2: `[About 50 seconds]

We keep everything about this trial fixed: the same vector z and the same label, "elephant". The only thing we change is the projector.

Left column: the projector was pretrained on sketches in Stage 2 and then adapted to EEG. Right column: it was trained on EEG only.

With Mistral, the left sentence is "A large elephant standing in a grassy field", which is close to the reference. Without Stage 2 it says "This is a picture of an elephant standing in a savannah." The object is the same. The short caption style is gone.

With Qwen the difference is larger. Without Stage 2, Qwen answers that no image was provided. The token means nothing to it.

One trial is only an illustration, so the dark bar gives the averages over all 1,987 test trials. ROUGE-1 is 32.5 against 30.3 for Mistral, and 30.0 against 18.8 for Qwen, where refusals rise from 0.4 to 14.6 percent.`,

  trace3: `[About 50 seconds]

Same trial again. Now we change what the language model receives.

First row, both inputs: the elephant caption from the last slide.

Second row, the EEG token alone, with no label. Mistral writes about penguins on ice. The elephant is gone.

Third row, the label alone. The elephant is back. The grey words are the prompt, which the model echoes under the authors' decoding rule.

Fourth row, the label with a random vector in place of the EEG token. Still an elephant in a savannah.

The bars on the right show this is not special to one trial. Over all test trials, captions name the true class 48.6 percent of the time with both inputs, 10.0 percent with the EEG token alone, and about 47 percent with the label alone or with a random vector.

So in this system the object name travels through the orange route. The next slide puts one more number on that.

[Only if asked] In about 7 percent of misclassified trials, the EEG-only caption still names the true class. Trial 5 in our walkthrough is an example: the label says guitar, and the EEG-only caption describes a train.`,

  repro: `[About 65 seconds]

Now the whole test set instead of one trial. We reproduced the system under the authors' protocol, with Mistral and Qwen, on the same 1,987 test trials.

On the left is the Stage 2 comparison you just saw, as an average. With Mistral: keeping the image-pretrained projector gives a ROUGE-1 of 32.5. Training the projector from scratch on EEG gives 30.3. So our reproduction recovers the benefit of image pretraining.

The right panel shaped the rest of the project. We split the test trials by whether the label in the prompt was correct. When it was correct, 1,150 trials, the caption named the true category in 963 of them. That is 83.7 percent. When it was wrong, 837 trials, the caption named the true category in 3. That is 0.4 percent.

To be careful: this is an association after stratifying by label correctness. We did not manipulate the label.

Still, the object name goes with the orange route. So what does the blue route add?`,

  why: `[About 75 seconds. This is the key transition; do not rush it.]

Now the step from the reproduction to our own experiment, with the two mugs.

Left panel. Knowing the word "mug" is enough to write "A mug sits on a table." That fits both mugs. To separate the white mug from the blue-striped one, the caption needs words like "white", "blue" or "striped". The label can't supply them, because the label is the same. Only the EEG vector could.

Middle panel. The original Stage 1 trains that vector with mean squared error against the sketch feature. MSE only measures distance, so these two errors of equal length get the same penalty.

Right panel. The language model may not treat them the same. After "a ceramic mug with", one error might leave the next-word probabilities almost unchanged. The other might make "blue" and "striped" much less likely. The bars are schematic. So the regression loss doesn't tell the encoder which directions matter for the words.

That gives us the hypothesis at the bottom. If we train the EEG encoder directly on next-word prediction, do the captions keep more of the differences between images of the same class?

For now it is only a question. Next: how we tested it.`,

  five: `[About 70 seconds]

We go back to Stage 1 and change only what supervises z.

On the left are the targets. Orange is the class loss, which every group keeps. Green is the sketch feature, scored with MSE or Huber. Magenta is language. The soft target is the next-word distribution from an image teacher: the same frozen projector and language model, fed the sketch instead of EEG. The hard target is the next word in the reference caption.

Now the rows. A is the original MSE baseline. B swaps in Huber: if that alone helps, we need no language explanation. C drops the features and only matches the teacher. D keeps Huber and adds the teacher. E keeps the same Huber term but uses the word that was actually written.

The comparison to remember is D against E, in the box at the bottom. The teacher spreads probability over several reasonable words. The reference gives only the one word someone wrote. Everything else is identical.

Now we need a test that can see the difference we care about.

[Only if asked] Each active term has weight 0.5. Token losses cover the caption and end-of-sequence positions. The KL uses temperature 1. The Huber threshold is 0.5. Every group adapts its own projector from the same Stage 2 image checkpoint.`,

  eval: `[About 70 seconds]

Here is the test, for one trial.

From the left. We take a validation EEG trial and let the model write a caption freely, with its own predicted label in the prompt. A frozen CLIP model then scores that caption against two photographs: the one the participant saw, and another photograph from the same category. If the viewed photo scores higher, that is a win. A tie counts one half.

Both photos are mugs, so saying "mug" gives no advantage. Only a detail can help.

We use 333 validation photographs and average the trials of each photo first, so each photo counts once. Chance is 50 percent. All five groups share one clean protocol, Mistral, and seed 42.

At the bottom are three numbers that measure different things. Forced choice: free generation, on validation. Classification accuracy: 40-way, on test. Caption loss: next-word prediction on validation, given the true label and the reference words so far.

Let's take the last two first.`,

  table2: `[About 50 seconds]

These rows come from Table II in our report.

In orange: group E, Huber plus the reference word, has the best test classification accuracy, 55.46 percent. The baseline A has 54.15. That is 1.31 percentage points, or 26 more trials out of 1,987.

In magenta: group C, teacher only, has the lowest validation caption loss, 1.3285. It also has the lowest classification accuracy.

So the two metrics pick different winners, and neither answers the mug question. Classification only has to pick the category. Caption loss is computed with the reference words handed to the model, so it scores one next word. It does not score a sentence the model continues from its own words.

So we let the model write freely.`,

  result: `[About 65 seconds]

Here is the main result.

Each row is one training objective. The dot is same-class forced-choice accuracy over the 333 validation photographs. The horizontal line is the 95 percent interval. The dashed line is chance, 50 percent.

Reading down: 50.5, 49.0, 51.1, 48.1 and 50.4 percent. Every interval includes 50.

On the right is the paired comparison we cared about most. E minus A is minus 0.1 percentage points, with an interval from minus 2.5 to plus 2.4. So E was the better classifier, but its captions were not measurably better at picking their own photograph.

Our conclusion is narrow on purpose. In this single-seed experiment, better classification did not come with a reliably detectable gain in telling same-class pictures apart. Small effects in either direction are still possible. And this is not a claim that EEG has no image detail. It describes this pipeline, this scorer and one training run.

Here is what that looks like for two real photographs.

[Only if asked] Other paired contrasts, in percentage points: D minus B is minus 0.9, interval minus 3.4 to plus 1.7. C minus A is plus 0.7, interval minus 1.6 to plus 3.0. D minus A is minus 2.3, interval minus 4.8 to plus 0.1. D minus E is minus 2.3, interval minus 4.8 to plus 0.2. All five planned intervals include zero.`,

  pair: `[About 50 seconds]

These are two real photographs from the validation set, both coffee mugs. The reference caption for photo 1 is "Two orange mugs with handles on a table." For photo 2 it is "A colorful ceramic mug with an apple and leaf design." Photo 2 is also the foil that the forced-choice test paired with photo 1.

We picked these trials by a fixed rule: same participant, same class, and all five encoders classify both trials correctly. So the label route works here for every group.

Now read down the two columns. All ten captions start with "A white coffee mug". None mentions orange, two mugs, an apple or a leaf. The details change from group to group, a cat, a man's face, "I love you", but they are not the details in the photos.

This is one pair, chosen to be typical. It illustrates the number on the previous slide; it does not add evidence to it.

[Only if asked] On these two trials CLIP still preferred the target photo in 9 of the 10 captions. Single-trial outcomes are noisy; only the average over 333 pictures is interpretable.
[Only if asked] At the vector level, in all five groups the EEG vectors of both trials are closer to the sketch of photo 1 than to the sketch of photo 2. So the vector does not separate these two mugs either. Over all validation pictures, the within-class comparison between EEG vectors and sketches is at chance for every group, 49.8 to 50.3 percent.`,

  close: `[About 55 seconds]

So, which mug did the participant see? With this setup, the caption still can't tell us. It names the mug, but it doesn't single out the photograph.

Three takeaways, and they are different kinds of evidence.

One, from the reproduction: whether the caption names the right object goes with whether the prompt label was right.

Two, from the five objectives: changing the supervision did change classification accuracy and next-word loss.

Three, on free generation: same-class forced choice stayed between 48.1 and 51.1 percent, with chance at 50.

Next, and this is future work we have not done: build stimulus pairs that differ only in color, texture or shape, annotate the words that separate them, and check step by step where each word gets lost.

The repository is in the footer. It needs access permission, so please ask us.

Thank you. We're happy to take questions.`,

  b1: `[Backup. Use only if asked about the follow-up pilot or about the scorer.]

This is Table III from our report, a ten-epoch pilot on validation. Three branches continued from the same group A checkpoint. R0 kept classification cross-entropy and MSE. R1 added a global image-contrastive term. R2 contrasted pictures within a category and was only evaluated at the representation level, so it is not in this table.

R1 moved the within-class embedding win rate by plus 0.79 percentage points over R0. On generated captions, the same-class choice changed by minus 1.0 points, and that interval includes zero. Cross-class foils were much easier for both, around 77 percent. So a small change in the embedding did not reach the sentence. This is exploratory: R1 was selected and evaluated on the same validation images, and we looked at several representation metrics.

The right box answers "can the scorer see anything?" With the target's reference caption, the scorer picks the target 92.2 percent of the time. With the image teacher's own generated caption it is 56.8 percent. That number describes one teacher, prompt and decoding rule. It is not an upper bound for the student.

Q&A notes:
- Fixed-prompt swap test: keeping group A's predicted class fixed and replacing the EEG with another trial from the same participant and category, the matched-minus-swapped difference ranged from minus 1.5 to plus 1.1 points across A to E, and every interval included zero.
- Subject 1 split audit: in the subject-wise analysis, missing records shifted picture positions for subject 1. Of 163 trials originally assigned to test, 87 mapped to pooled Stage 1 training trials and 19 to validation trials. We realigned by picture identity: 161 held-out trials and 48.4 percent classification accuracy. Both pooled experiments used the original image-disjoint split.
- Decoding anomalies: label-only outputs echoed the prompt, and Qwen often refused with random embeddings (78.7 percent refusals in OBJ+RAND). That is why A to E share one clean decoding rule.`,

  b2: `[Backup. Use for questions about sources or how to rerun the work.]

The reference numbers match our report. The system we reproduced is reference 1, Thought2Text by Mishra and colleagues. The data come from Spampinato and colleagues, and the ChannelNet encoder from Palazzo and colleagues. The soft-target idea is knowledge distillation from Hinton and colleagues, applied at the word level as discussed by Kim and Rush. The same-class foil follows the control principle of Goyal and colleagues in visual question answering. Reference 18, by Li and colleagues, is the caution about block-design EEG experiments, which limits what we can say about the neural origin of a class-level signal.

On the right are the resources. Our repository is public. The result tables map to branches in it, so each number on the slides can be traced to a report.

Q&A notes:
- If someone asks about THINGS-EEG2: after the midterm we ported the generation pipeline to THINGS-EEG2. In an exploratory single-subject run, sub-01's EEG retrieved the target in 31 of 200 cases, 15.5 percent Top-1 in a 200-image gallery. That is a separate image-retrieval experiment. It is not part of the Thought2Text comparison in this talk.
- Limits to state plainly: one training seed, no completed human evaluation, and bootstrap intervals that describe variation across pictures, not across training seeds.`,

};
