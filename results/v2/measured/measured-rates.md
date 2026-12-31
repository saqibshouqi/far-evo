# What was measured (ADR 0029)

Intervals are 95% bootstrap intervals over parent runs.

## Second model: ibm-granite_granite-3.3-8b-instruct  <- the second-model check

  replies not readable: 0 of 4342 (0.0%), counted as no alarm
  alarm on a mistake that caused failure          42.2%  [ 32.7,  50.7]  (n=154, parents=71)
    ... decision mistakes (wrong action)          51.9%  [ 41.4,  62.5]  (n=77, parents=56)
    ... memory mistakes (wrong memory)            32.5%  [ 20.3,  44.3]  (n=77, parents=58)
  alarm on a mistake the agent survived           57.3%  [ 50.9,  63.7]  (n=164, parents=76)
  alarm on later steps of a failed run            25.2%  [ 21.0,  29.7]  (n=1741, parents=81)
  alarm on an ordinary step (clean runs)          13.9%  [ 11.4,  16.8]  (n=2283, parents=191)
    ... in successful clean runs only              7.2%  [  5.4,   9.0]  (n=956, parents=85)
  AUC, harmful mistake vs ordinary step           63.9%  [ 58.8,  68.2]  (n=2437, parents=191)
  by fault type, alarm on the planted step:
      M1                                          40.0%  [ 20.0,  60.0]  (n=25, parents=25)
      M2                                          28.8%  [ 17.3,  42.3]  (n=52, parents=52)
      P1                                          76.5%  [ 52.9,  94.1]  (n=17, parents=17)
      R1                                          34.4%  [ 18.8,  50.0]  (n=32, parents=32)
      T1                                          57.1%  [ 39.3,  75.0]  (n=28, parents=28)
  by action class, alarm on an ordinary step:
      R                                            7.7%  [  5.6,  10.0]  (n=1171, parents=191)
      C                                           25.4%  [ 20.1,  30.8]  (n=658, parents=170)
      K                                           12.9%  [  7.1,  19.1]  (n=139, parents=101)
      P                                            9.6%  [  3.2,  17.6]  (n=135, parents=81)
      I                                           16.4%  [  9.6,  23.1]  (n=177, parents=150)

## Judge: ibm-granite_granite-3.3-8b-instruct

  154 planted failures scored, 0 unreadable
  names the planted step exactly                  37.7%  [ 29.1,  45.9]  (n=154, parents=71)
    ... within one step                           55.2%  [ 46.0,  63.9]  (n=154, parents=71)
    ... decision mistakes                         44.2%  [ 33.3,  56.0]  (n=77, parents=56)
    ... memory mistakes                           31.2%  [ 21.3,  41.6]  (n=77, parents=58)

## Judge: Qwen_Qwen3-8B

  154 planted failures scored, 0 unreadable
  names the planted step exactly                  34.4%  [ 26.2,  42.7]  (n=154, parents=71)
    ... within one step                           54.5%  [ 44.3,  64.8]  (n=154, parents=71)
    ... decision mistakes                         35.1%  [ 25.6,  45.0]  (n=77, parents=56)
    ... memory mistakes                           33.8%  [ 23.3,  44.4]  (n=77, parents=58)

## Restart with a L2 note (139 failures)

  success with the note                           39.6%  [ 32.7,  46.4]  (n=139, parents=67)
  success without a note (stored restarts)        21.9%  [ 15.9,  28.7]  (n=139, parents=67)
  success with memory refresh only                36.5%  [ 28.7,  44.4]  (n=104, parents=60)
  gain from the note                              17.6%  [ 11.2,  24.5]  (n=139, parents=67)
    ... decision mistakes                         19.9%  [  9.7,  30.8]  (n=73, parents=54)
    ... memory mistakes                           15.2%  [  6.8,  23.9]  (n=66, parents=53)

## Restart with a L1 note (139 failures)

  success with the note                           27.7%  [ 21.3,  34.0]  (n=139, parents=67)
  success without a note (stored restarts)        21.9%  [ 15.6,  28.4]  (n=139, parents=67)
  success with memory refresh only                36.5%  [ 28.3,  44.6]  (n=104, parents=60)
  gain from the note                               5.8%  [ -0.8,  11.8]  (n=139, parents=67)
    ... decision mistakes                         11.6%  [  1.4,  22.3]  (n=73, parents=54)
    ... memory mistakes                           -0.8%  [ -7.4,   4.8]  (n=66, parents=53)
