# Test retrieval cases — contrastive_seed2023_lr2.0e-4

35 of 200 conditions have the correct picture ranked first.

## Correct at rank 1

antelope, balance_beam, bike, breadbox, buggy, bullet, cat, cd_player, chaps, coat, coffeemaker, crab, cruise_ship, dessert, flamingo, freezer, glove, gopher, jelly_bean, ladle, lamb, meatloaf, metal_detector, mussel, nightstand, pear, piglet, popsicle, sandpaper, sausage, seaweed, spoon, table, tube_top, windshield

## Most confident errors (largest score gap between the wrong 1st pick and the true picture)

| true picture | rank | score(true) | 1st pick (score) | 2nd pick | 3rd pick | image similarity 1st pick ↔ true |
|---|---|---|---|---|---|---|
| cupcake | 93 | 0.021 | buggy (0.261) | coffeemaker | golf_cart | 0.453 |
| skateboard | 63 | 0.044 | balance_beam (0.267) | breadbox | ladle | 0.512 |
| hammer | 32 | 0.076 | cart (0.292) | balance_beam | sleeping_bag | 0.614 |
| kneepad | 31 | 0.059 | glove (0.276) | headscarf | tube_top | 0.522 |
| paperweight | 111 | 0.018 | coffeemaker (0.217) | dessert | pie | 0.363 |
| drum | 74 | 0.057 | coffeemaker (0.253) | buggy | vise | 0.462 |
| ice_pack | 79 | 0.033 | jelly_bean (0.224) | popsicle | strawberry | 0.488 |
| french_horn | 53 | 0.059 | buggy (0.240) | cart | metal_detector | 0.482 |
| face_mask | 155 | -0.007 | scallion (0.173) | radish | popsicle | 0.472 |
| chopsticks | 36 | 0.082 | balance_beam (0.248) | slingshot | unicycle | 0.443 |
| pocket | 17 | 0.090 | balance_beam (0.251) | cart | bush | 0.501 |
| onion | 93 | 0.028 | chopsticks (0.188) | slingshot | candlestick | 0.480 |
| laundry_basket | 19 | 0.133 | coffeemaker (0.290) | nightstand | treadmill | 0.602 |
| banana | 55 | 0.068 | chopsticks (0.225) | brace | cd_player | 0.530 |
| crumb | 29 | 0.090 | coffeemaker (0.227) | treadmill | freezer | 0.411 |
| tick | 29 | 0.100 | dragonfly (0.235) | tiara | caterpillar | 0.628 |
| mosquito | 23 | 0.120 | pocketknife (0.255) | punch2 | vise | 0.587 |
| volleyball | 63 | 0.070 | coffeemaker (0.205) | modem | vise | 0.459 |
| wheat | 60 | 0.045 | cart (0.178) | balance_beam | chime | 0.626 |
| ferry | 11 | 0.168 | coffeemaker (0.299) | modem | cd_player | 0.413 |
| pajamas | 17 | 0.116 | glove (0.247) | dragonfly | headscarf | 0.703 |
| popcorn | 31 | 0.118 | hamburger (0.246) | meatloaf | mussel | 0.720 |
| boat | 61 | 0.065 | coffeemaker (0.193) | vise | wok | 0.421 |
| wheelchair | 23 | 0.121 | nightstand (0.247) | cart | chest2 | 0.471 |
| pigeon | 20 | 0.189 | beaver (0.314) | gopher | possum | 0.690 |

## Near misses (true picture ranked 2nd, 3rd, ...)

| true picture | rank | score(true) | 1st pick (score) | 2nd pick | 3rd pick | image similarity 1st pick ↔ true |
|---|---|---|---|---|---|---|
| blowtorch | 2 | 0.165 | spoon (0.171) | blowtorch | backscratcher | 0.629 |
| bonnet | 2 | 0.189 | dragonfly (0.195) | bonnet | tube_top | 0.521 |
| beaver | 2 | 0.318 | gopher (0.359) | beaver | cheetah | 0.748 |
| bread | 2 | 0.205 | meatloaf (0.241) | bread | sausage | 0.719 |
| cart | 2 | 0.264 | buggy (0.271) | cart | golf_cart | 0.533 |
| caterpillar | 2 | 0.180 | dragonfly (0.183) | caterpillar | strawberry | 0.757 |
| bush | 2 | 0.224 | balance_beam (0.293) | bush | bench | 0.576 |
| crepe | 2 | 0.241 | dessert (0.260) | crepe | calamari | 0.743 |
| dreidel | 2 | 0.152 | bullet (0.197) | dreidel | cd_player | 0.580 |
| punch2 | 2 | 0.188 | chopsticks (0.248) | punch2 | vise | 0.637 |
| jeep | 2 | 0.232 | buggy (0.288) | jeep | ferry | 0.660 |
| jukebox | 2 | 0.183 | buggy (0.198) | jukebox | treadmill | 0.473 |
| slingshot | 2 | 0.187 | piglet (0.195) | slingshot | beaver | 0.520 |
| treadmill | 2 | 0.209 | cart (0.235) | treadmill | buggy | 0.614 |
| suit | 2 | 0.244 | coverall (0.258) | suit | chaps | 0.633 |
| crib | 3 | 0.199 | balance_beam (0.317) | cart | crib | 0.533 |
| music_box | 3 | 0.201 | coffeemaker (0.256) | vise | music_box | 0.478 |
| ostrich | 3 | 0.161 | slingshot (0.180) | pickax | ostrich | 0.521 |
| possum | 3 | 0.313 | gopher (0.334) | beaver | possum | 0.718 |
| wallpaper | 3 | 0.149 | balance_beam (0.199) | bush | wallpaper | 0.480 |
| spatula | 3 | 0.207 | cart (0.223) | backscratcher | spatula | 0.638 |
| duffel_bag | 3 | 0.154 | nightstand (0.168) | vise | duffel_bag | 0.516 |
| calamari | 3 | 0.197 | dessert (0.210) | jelly_bean | calamari | 0.632 |
| bench | 3 | 0.226 | cart (0.253) | balance_beam | bench | 0.653 |
| golf_cart | 4 | 0.216 | cart (0.282) | buggy | jeep | 0.701 |
