package utils;

import org.apache.commons.math3.stat.descriptive.SummaryStatistics;

public class Transformation {
	
	public enum Transform {
		pow2, log, log1, sqrt, div, zScore, scale01, pca, none
	}
	
	public Transform t = null;
	public int[] idx = null;
		
	public Transformation( Transform type, int[] idx ) {
		this.t = type;
		this.idx = idx;
	}
	
	public Transformation( Transform type ) {
		this.t = type;
		this.idx = null;
	}
	
	public double normalize(double d, SummaryStatistics ds, boolean inv) {
		
		double nd;
		if (t == Transform.zScore) {
			double sd = ds.getStandardDeviation();
			assert !Double.isNaN(sd) && sd > 0 : sd;
			
			if (!inv)
				nd = (d - ds.getMean()) / sd;
			else
				nd = d * sd + ds.getMean();
		} else if (t == Transform.scale01)
			if (!inv)
				nd = (d - ds.getMin()) / (ds.getMax() - ds.getMin());
			else
				nd = d * (ds.getMax() - ds.getMin()) + ds.getMin();
		else if (t == Transform.sqrt)
			if (!inv)
				nd = Math.sqrt(d);
			else
				nd = Math.pow(d, 2);
		else if (t == Transform.log)
			if (!inv)
				nd = Math.log(d);
			else
				nd = Math.exp(d);
		else if (t == Transform.log1)
			if (!inv)
				nd = Math.log(d + 1.0);
			else
				nd =  Math.exp(d) - 1;
		else if (t == Transform.none)
			nd = d;
		else
			throw new RuntimeException(t + " not supported!");
		return nd;
	}

}
