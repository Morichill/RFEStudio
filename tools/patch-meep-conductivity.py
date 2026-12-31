"""Opt-in box averaging of diagonal D conductivity in the pinned Meep 1.36 build."""
import argparse
from pathlib import Path


START = 'double geom_epsilon::conductivity(meep::component c, const meep::vec &r) {'
ANCHOR = '  // if the user specified scalar absorbing layers, add their conductivities'
AVERAGE = r'''
  // Width of the Yee cell in Meep length units. Disabled in stock runs.
  static const double width = [] {
    const char *value = std::getenv("RFE_MEEP_SIGMA_WIDTH_UM");
    const double requested = value ? std::strtod(value, nullptr) : 0.;
    return std::isfinite(requested) && requested > 0. ? requested : 0.;
  }();
  if (width > 0. && r.dim == meep::D3 &&
      (c == meep::Dx || c == meep::Dy || c == meep::Dz)) {
    static const bool announced = [] {
      meep::master_printf("RFE: D conductivity box averaging enabled\n");
      return true;
    }();
    (void)announced;
    meep::volume cell(r);
    LOOP_OVER_DIRECTIONS(r.dim, d) {
      cell.set_direction_min(d, r.in_direction(d) - .5 * width);
      cell.set_direction_max(d, r.in_direction(d) + .5 * width);
    }
    vector3 p, shift;
    const geometric_object *object = nullptr;
    material_type front, behind;
    medium_struct *a, *b;
    if (get_front_object(cell, geometry_tree, p, &object, shift, front, behind) &&
        is_medium(front, &a) && is_medium(behind, &b)) {
      const double first = get_cnd(c, a), second = get_cnd(c, b);
      cond_val = first;
      if (object && first != second) {
        geom_box pixel = gv2box(cell);
        pixel.low = vector3_minus(pixel.low, shift);
        pixel.high = vector3_minus(pixel.high, shift);
        const double fill = std::max(0., std::min(1., box_overlap_with_object(pixel, *object, 1.e-4, 1000)));
        cond_val = fill * first + (1. - fill) * second;
      }
    }
    else {
      // When several interfaces meet, sample the eight subcell centers.
      cond_val = 0.;
      for (int x : {-1, 1})
        for (int y : {-1, 1})
          for (int z : {-1, 1}) {
            const meep::vec point(r.in_direction(meep::X) + x * .25 * width,
                                  r.in_direction(meep::Y) + y * .25 * width,
                                  r.in_direction(meep::Z) + z * .25 * width);
            material_type local;
            get_material_pt(local, point);
            if (is_medium(local, &a)) cond_val += .125 * get_cnd(c, a);
            material_gc(local);
          }
    }
  }

'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    path = args.source/'src/meepgeom.cpp'
    source = path.read_text(encoding='utf-8')
    if source.count(START) != 1 or source.count(ANCHOR) != 1 or 'RFE_MEEP_SIGMA_WIDTH_UM' in source:
        raise ValueError('Expected the unpatched Meep 1.36 conductivity implementation.')
    path.write_text('#include <cstdlib>\n'+source.replace(ANCHOR, AVERAGE+ANCHOR, 1), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
