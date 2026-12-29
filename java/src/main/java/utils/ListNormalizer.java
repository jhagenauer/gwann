package utils;

import java.util.List;

import org.apache.commons.math3.stat.descriptive.SummaryStatistics;

public class ListNormalizer extends Normalizer {
			
	public ListNormalizer( Transformation[] transf, List<double[]> samples ) {
		this.transf = transf;
		
		this.ds = new SummaryStatistics[transf.length][];
		this.idx = new int[transf.length][];		
		for( int i = 0; i < transf.length; i++ ) {
			
			Transformation t = transf[i];
			if( t.idx != null )
				this.idx[i] = t.idx;
			else {
				this.idx[i] = new int[samples.get(0).length];
				for( int j = 0; j < this.idx[i].length; j++ )
					this.idx[i][j] = j;
			}
												
			// calculate summary statistics before applying t
			this.ds[i] = new SummaryStatistics[idx[i].length];
			for( int j = 0; j < idx[i].length; j++ ) {
				this.ds[i][j] = new SummaryStatistics();
				for( double[] d : samples )
					this.ds[i][j].addValue(d[idx[i][j]]);				
				assert !Double.isNaN( ds[i][j].getMean() ) : "NaN. Transform index: " + i + ", var index :" + j+", size: "+ds[i][j].getN()+", var: "+ds[i][j].getVariance();				
			}
			
			// normalize
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < samples.size(); k++ )
					samples.get(k)[idx[i][j]] = t.normalize(samples.get(k)[idx[i][j]], ds[i][j], false);			
		}
	}
	
	public void normalize(List<double[]> samples ) {	
		assert !samples.isEmpty();
		
		for( int i = 0; i < transf.length; i++ ) {
			Transformation t = transf[i];
			
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < samples.size(); k++ )
					samples.get(k)[idx[i][j]] = t.normalize(samples.get(k)[idx[i][j]], ds[i][j], false);
		}
	}
		
	public void denormalize(List<double[]> samples ) {
		for( int i = transf.length-1; i >= 0 ; i-- ) {
			Transformation t = transf[i];
			
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < samples.size(); k++ )
					samples.get(k)[idx[i][j]] = t.normalize(samples.get(k)[idx[i][j]], ds[i][j], true);
		}
	}
	
	// denormalize column fa[j] of sample d
	public void denormalize(double[] d, int j ) {
		for( int i = transf.length-1; i >= 0 ; i-- ) {
			Transformation t = transf[i];
			d[idx[i][j]] = t.normalize(d[idx[i][j]], ds[i][j], true);
		}
	}
}
