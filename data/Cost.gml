graph [
  name "cost239"
  directed 0
  stats [
    nodes 11
    links 26
    demands 0
    min_degree 3
    avg_degree 4.73
    std_degree 1.01
    max_degree 7
    gini 0.20
    min_link_len 174.0
    avg_link_len 468.42
    max_link_len 953.0
    diameter_len 2000.0
    diameter_hops 5
    avg_sdp_num 1.0
    max_sdp_num 4
    avg_sdp_hops 2.5
    avg_sdp_len 1000.0
    avg_adp_num 3.0
    max_adp_num 7
    avg_adp_hops 3.0
    avg_adp_len 1500.0
  ]
  node [
    id 0
    label "London"
    lon -0.13
    lat 51.51
    dz 1
  ]
  node [
    id 1
    label "Amsterdam"
    lon 4.89
    lat 52.37
    dz 2
  ]
  node [
    id 2
    label "Brussels"
    lon 4.35
    lat 50.85
    dz 2
  ]
  node [
    id 3
    label "Paris"
    lon 2.35
    lat 48.86
    dz 3
  ]
  node [
    id 4
    label "Berlin"
    lon 13.40
    lat 52.52
    dz 4
  ]
  node [
    id 5
    label "Copenhagen"
    lon 12.57
    lat 55.68
    dz 5
  ]
  node [
    id 6
    label "Munich"
    lon 11.58
    lat 48.14
    dz 6
  ]
  node [
    id 7
    label "Zurich"
    lon 8.54
    lat 47.38
    dz 6
  ]
  node [
    id 8
    label "Milan"
    lon 9.19
    lat 45.46
    dz 6
  ]
  node [
    id 9
    label "Prague"
    lon 14.44
    lat 50.08
    dz 4
  ]
  node [
    id 10
    label "Vienna"
    lon 16.37
    lat 48.21
    dz 7
  ]
  edge [
    source 0
    target 1
    dist 358.0
    dz "1,2"
  ]
  edge [
    source 0
    target 2
    dist 319.0
    dz "1,2"
  ]
  edge [
    source 0
    target 3
    dist 343.0
    dz "1,3"
  ]
  edge [
    source 1
    target 2
    dist 174.0
    dz 2
  ]
  edge [
    source 1
    target 4
    dist 577.0
    dz "2,4"
  ]
  edge [
    source 1
    target 5
    dist 621.0
    dz "2,5"
  ]
  edge [
    source 2
    target 3
    dist 263.0
    dz "2,3"
  ]
  edge [
    source 2
    target 4
    dist 651.0
    dz "2,4"
  ]
  edge [
    source 2
    target 7
    dist 491.0
    dz "2,6"
  ]
  edge [
    source 3
    target 7
    dist 436.0
    dz "3,6"
  ]
  edge [
    source 3
    target 8
    dist 639.0
    dz "3,6"
  ]
  edge [
    source 4
    target 5
    dist 355.0
    dz "4,5"
  ]
  edge [
    source 4
    target 6
    dist 504.0
    dz "4,6"
  ]
  edge [
    source 4
    target 9
    dist 280.0
    dz 4
  ]
  edge [
    source 4
    target 10
    dist 524.0
    dz "4,7"
  ]
  edge [
    source 6
    target 7
    dist 260.0
    dz 6
  ]
  edge [
    source 6
    target 8
    dist 365.0
    dz 6
  ]
  edge [
    source 6
    target 10
    dist 356.0
    dz "6,7"
  ]
  edge [
    source 7
    target 8
    dist 216.0
    dz 6
  ]
  edge [
    source 8
    target 10
    dist 698.0
    dz "6,7"
  ]
  edge [
    source 9
    target 10
    dist 253.0
    dz "4,7"
  ]
  edge [
    source 0
    target 5
    dist 953.0
    dz "1,5"
  ]
  edge [
    source 1
    target 3
    dist 430.0
    dz "2,3"
  ]
  edge [
    source 3
    target 4
    dist 877.0
    dz "3,4"
  ]
  edge [
    source 5
    target 9
    dist 634.0
    dz "5,4"
  ]
  edge [
    source 7
    target 10
    dist 602.0
    dz "6,7"
  ]
]