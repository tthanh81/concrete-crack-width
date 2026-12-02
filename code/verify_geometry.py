from pathlib import Path
import json
import numpy as np
from shapely.geometry import Polygon,Point
from prepare_geometry import prepare
ROOT=Path(__file__).resolve().parents[1]

def rec(outer,holes=None,A=(-2,1),B=(6,1),centre=(2,1)):
 return dict(A_loc=A,B_loc=B,p_grid_loc=centre,masks_xy=[outer] if outer else [],
   masks_holes=[holes or []] if outer else [])

def main():
 cases=[('rectangle',rec([(0,0),(4,0),(4,2),(0,2)]),'valid'),
  ('concave',rec([(0,0),(4,0),(4,1),(2,1),(2,3),(0,3)],A=(-2,.5),B=(6,.5),centre=(2,.5)),'valid'),
  ('hole',rec([(0,0),(4,0),(4,4),(0,4)],holes=[[(1,1),(3,1),(3,3),(1,3)]],A=(-1,2),B=(5,2),centre=(0.5,2)),'valid'),
  ('empty',rec([]),'no_valid_mask'),
  ('outside',rec([(0,0),(4,0),(4,2),(0,2)],A=(-1,3),B=(6,3)),'no_intersection'),
  ('point',rec([(0,0),(4,0),(4,2),(0,2)],A=(-1,-1),B=(0,0)),'point_intersection'),
  ('selfcross',rec([(0,0),(4,4),(0,4),(4,0)]),'no_valid_mask')]
 rows=[]
 for name,r,status in cases:
  info,g=prepare(r)
  assert info['status']==status,(name,info)
  if g:
   Q=Polygon(g['Q_outer'],g['Q_holes']);S=Polygon(g['S']);assert S.difference(Q).area<1e-8
   assert S.contains(Point(g['a'])) and S.contains(Point(g['b']))
   assert S.equals(S.convex_hull) or S.symmetric_difference(S.convex_hull).area<1e-8
  rows.append(dict(case=name,**info))
 (ROOT/'results/verification/geometry_checks.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print('PASSED',len(rows))

if __name__=='__main__':main()
